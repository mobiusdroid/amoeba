"""`export memories --to-openwebui`: chat-only memories stay private unless asked for,
and a bad answer from the server is a one-line error, not a traceback."""

from __future__ import annotations

import json

import httpx
import pytest

from amoeba import cli, client, openwebui
from amoeba.db import DB


class FakeWebUI:
    """Records memories POSTed to it; serves `listing` for the GET."""

    def __init__(self, listing='[]', get_status=200, post_status=200, fail_posts_after=None):
        self.listing, self.get_status, self.post_status = listing, get_status, post_status
        self.fail_posts_after, self.added = fail_posts_after, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(self.get_status, text=self.listing,
                                  headers={"content-type": "application/json"})
        if self.fail_posts_after is not None and len(self.added) >= self.fail_posts_after:
            raise httpx.ConnectError("refused", request=request)
        self.added.append(json.loads(request.content)["content"])
        return httpx.Response(self.post_status, json={})


@pytest.fixture
def webui(monkeypatch):
    server = FakeWebUI()

    def fake_client(url, key, **kw):
        return httpx.Client(base_url=url, transport=httpx.MockTransport(server))
    monkeypatch.setattr(client, "http_client", fake_client)
    return server


@pytest.fixture
def setup(tmp_path, monkeypatch):
    conf = tmp_path / "config.toml"
    conf.write_text(f'data_dir = "{tmp_path}"\n')
    conf.chmod(0o600)
    monkeypatch.setenv("AMOEBA_OPENWEBUI_KEY", "test-key")
    db = DB(tmp_path / "chat.db")
    chat = db.create_chat("private chat")
    db.add_memory("likes tea")
    db.add_memory("a secret kept to one chat", chat_id=chat)
    db.close()
    return ["--config", str(conf), "export", "memories", "--to-openwebui", "http://localhost:8080"]


def test_only_global_memories_are_sent_by_default(webui, setup, capsys):
    assert cli.main(setup) == 0
    assert webui.added == ["likes tea"]
    out = capsys.readouterr().out
    assert "1 added" in out and "1 chat-only memories were not sent" in out


def test_chat_memories_are_sent_when_asked(webui, setup, capsys):
    assert cli.main(setup + ["--include-chat-memories"]) == 0
    assert webui.added == ["likes tea", "a secret kept to one chat"]
    assert "including 1 chat-only" in capsys.readouterr().out


def test_existing_and_repeated_memories_are_skipped(webui):
    webui.listing = json.dumps([{"content": " likes tea "}, {"content": 5}, "junk", None])
    stats = openwebui.push_memories("http://x", "k", ["likes tea", "new", "new"])
    assert webui.added == ["new"]
    assert stats == {"added": 1, "skipped": 2}


@pytest.mark.parametrize("listing, get_status, message", [
    ('{"detail": "no"}', 200, "unexpected response"),
    ("<html>login</html>", 200, "did not return JSON"),
    ("[]", 401, "HTTP 401: check the API key"),
    ("[]", 500, "HTTP 500"),
])
def test_bad_answers_are_one_line_errors(webui, setup, capsys, listing, get_status, message):
    webui.listing, webui.get_status = listing, get_status
    assert cli.main(setup) == 1
    err = capsys.readouterr().err
    assert message in err and "Traceback" not in err
    assert webui.added == []


def test_failure_part_way_reports_what_was_added(webui):
    webui.fail_posts_after = 1
    with pytest.raises(openwebui.PushError) as e:
        openwebui.push_memories("http://x", "k", ["one", "two"])
    assert "lost the connection" in str(e.value) and "1 memories were added" in str(e.value)


def test_unreachable_server(monkeypatch, setup, capsys):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)
    monkeypatch.setattr(client, "http_client", lambda url, key, **kw: httpx.Client(
        base_url=url, transport=httpx.MockTransport(refuse)))
    assert cli.main(setup) == 1
    assert "cannot reach http://localhost:8080 (ConnectError)" in capsys.readouterr().err
