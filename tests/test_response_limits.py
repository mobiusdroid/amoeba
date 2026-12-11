"""Whatever answers at server_url or --to-openwebui could send an endless body, an endless
line or an endless reply. amoeba stops reading at a limit instead of using up all memory,
and keeps what a reply had so far."""

from __future__ import annotations

import json

import httpx
import pytest

from amoeba import client, openwebui
from amoeba.client import Client, ServerError, TooLarge, http_client
from amoeba.config import Config

KB = 1024


class Endless:
    """A response body that never ends (or ends after `total` bytes), counting what was
    actually pulled from it."""

    def __init__(self, piece: bytes, total: int | None = None, head: bytes = b""):
        self.piece, self.total, self.head, self.sent = piece, total, head, 0

    def __iter__(self):
        if self.head:
            self.sent += len(self.head)
            yield self.head
        while self.total is None or self.sent < self.total:
            self.sent += len(self.piece)
            yield self.piece


def client_for(handler) -> Client:
    c = Client(Config())
    c.http.close()
    c.http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    return c


@pytest.fixture
def small(monkeypatch):
    """Limits small enough to test quickly; the logic is the same."""
    monkeypatch.setattr(client, "MAX_JSON", 64 * KB)
    monkeypatch.setattr(client, "MAX_ERROR", 4 * KB)
    monkeypatch.setattr(client, "MAX_EVENT", 16 * KB)
    monkeypatch.setattr(client, "MAX_REPLY", 50_000)


def event(content=None, reasoning=None) -> bytes:
    delta = {k: v for k, v in (("content", content), ("reasoning_content", reasoning)) if v}
    return b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode() + b"\n\n"


# -- /props ---------------------------------------------------------------------------------

def test_endless_props_is_an_error_not_a_hang(small):
    body = Endless(b" " * KB, head=b'{"n_ctx": 1, "x": "')
    c = client_for(lambda req: httpx.Response(200, content=body))
    assert c.props() == {} and "larger than" in c.props_error
    assert body.sent <= 64 * KB + KB


def test_props_with_a_huge_declared_length_is_not_read(small):
    body = Endless(b" " * KB, total=10 * KB)
    c = client_for(lambda req: httpx.Response(
        200, content=body, headers={"content-length": str(10 ** 12)}))
    assert c.props() == {} and "larger than" in c.props_error
    assert body.sent == 0


def test_props_just_under_the_limit_is_read(small):
    text = json.dumps({"n_ctx": 4096, "pad": "x" * (60 * KB)})
    c = client_for(lambda req: httpx.Response(200, text=text))
    assert c.n_ctx() == 4096 and c.props_error is None


def test_endless_props_error_body_is_cut_short(small):
    body = Endless(b"e" * KB)
    c = client_for(lambda req: httpx.Response(500, content=body))
    c.props()
    assert c.props_error.startswith("/props returned 500: eee") and len(c.props_error) < 600
    assert body.sent <= 5 * KB


# -- streamed replies -----------------------------------------------------------------------

def test_endless_line_stops_the_reply(small):
    body = Endless(b"a" * KB, head=b"data: ")
    c = client_for(lambda req: httpx.Response(200, content=body))
    with pytest.raises(TooLarge, match="event larger than"):
        list(c.stream_chat([]))
    assert body.sent <= 18 * KB


def test_endless_reply_stops_and_keeps_what_came(small):
    body = Endless(event(content="word " * 100))
    c = client_for(lambda req: httpx.Response(200, content=body))
    got = []
    with pytest.raises(TooLarge, match="reply passed"):
        for kind, val in c.stream_chat([]):
            got.append(val)
    assert 45_000 <= len("".join(got)) <= 50_000
    assert body.sent < 100 * KB


def test_endless_reasoning_counts_too(small):
    body = Endless(event(reasoning="hm " * 100))
    c = client_for(lambda req: httpx.Response(200, content=body))
    with pytest.raises(TooLarge):
        list(c.stream_chat([]))


def test_lines_without_data_do_not_build_up(small):
    # Many ordinary short lines are fine however many there are: nothing is kept.
    body = Endless(b": keep-alive\n", total=200 * KB)
    c = client_for(lambda req: httpx.Response(200, content=body))
    assert list(c.stream_chat([]))[-1][0] == "done"


def test_normal_stream_split_anywhere_still_works(small):
    data = (event(reasoning="think ") + event(content="héllo ") + event(content="wörld")
            + b"data: [DONE]\r\n\r\n")

    def pieces():                      # one byte at a time: lines and UTF-8 split everywhere
        for i in range(len(data)):
            yield data[i:i + 1]
    c = client_for(lambda req: httpx.Response(200, content=pieces()))
    out = list(c.stream_chat([]))
    assert out[:3] == [("reasoning", "think "), ("content", "héllo "), ("content", "wörld")]


def test_endless_error_body_is_cut_short(small):
    body = Endless(b"x" * KB)
    c = client_for(lambda req: httpx.Response(500, content=body))
    with pytest.raises(ServerError, match="HTTP 500: xxx") as e:
        list(c.stream_chat([]))
    assert len(str(e.value)) < 600 and body.sent <= 5 * KB


def test_the_repl_shows_the_error_and_keeps_the_partial_reply(small, capsys):
    from amoeba.repl import Repl
    r = Repl.__new__(Repl)
    r.cfg, r.markdown = Config(), False
    r.client = client_for(lambda req: httpx.Response(200, content=Endless(event(content="ab"))))
    res = r.stream([])
    assert len(res.text) == 50_000 and "reply passed" in res.error
    assert "reply passed" in capsys.readouterr().out


def test_real_limits_are_far_above_real_replies():
    assert client.MAX_EVENT >= 1024 * KB and client.MAX_REPLY >= 10_000_000
    assert client.MAX_JSON >= 8 * 1024 * KB


def test_no_compressed_responses_are_asked_for():
    with http_client("http://localhost:1", "") as h:
        assert h.headers["accept-encoding"] == "identity"


# -- Open WebUI (export memories --to-openwebui) ----------------------------------------------

@pytest.fixture
def webui(monkeypatch, small):
    handler = {}

    def fake_client(url, key, **kw):
        return httpx.Client(base_url=url,
                            transport=httpx.MockTransport(lambda req: handler["f"](req)))
    monkeypatch.setattr(client, "http_client", fake_client)
    return handler


def test_endless_memory_list_is_an_error(webui):
    body = Endless(b" " * KB, head=b'[{"content": "')
    webui["f"] = lambda req: httpx.Response(200, content=body)
    with pytest.raises(openwebui.PushError, match="larger than"):
        openwebui.push_memories("http://x", "k", ["a"])
    assert body.sent <= 65 * KB


def test_answer_to_adding_a_memory_is_not_read(webui):
    bodies = []

    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, json=[])
        bodies.append(Endless(b"z" * KB))
        return httpx.Response(200, content=bodies[-1])
    webui["f"] = handler
    assert openwebui.push_memories("http://x", "k", ["a", "b"]) == {"added": 2, "skipped": 0}
    assert all(b.sent <= 64 * KB for b in bodies)
