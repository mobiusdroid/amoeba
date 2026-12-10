"""Importing Open WebUI export files that are malformed or crafted: no hang, no crash,
no half-imported chats."""

from __future__ import annotations

import json
import math
import signal

import pytest

from amoeba import openwebui
from amoeba.db import DB


@pytest.fixture(autouse=True)
def time_limit():
    """Fail instead of hanging forever (the bug this guards against was an endless loop)."""
    def stop(*_):
        raise TimeoutError("import did not finish")
    old = signal.signal(signal.SIGALRM, stop)
    signal.alarm(5)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


@pytest.fixture
def db(tmp_path):
    d = DB(tmp_path / "chat.db")
    yield d
    d.close()


def chat(cid="c1", title="t", **msg):
    m = {"id": "m1", "role": "user", "content": "hi", **msg}
    return {"id": cid, "title": title,
            "chat": {"history": {"currentId": "m1", "messages": {"m1": m}}}}


def run(db, items, **kw):
    logs = []
    stats = openwebui.import_chats(db, items, None, log=logs.append, **kw)
    return stats, logs


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, 1e400, -5, 0, True,
                                   "inf", "nan", "x", [], {}])
def test_bad_timestamps_are_ignored(value):
    assert openwebui._ts(value) is None


def test_good_timestamps():
    assert openwebui._ts(1700000000) == 1700000000
    assert openwebui._ts(1700000000123) == pytest.approx(1700000000.123)
    assert openwebui._ts("1700000000") == 1700000000


def test_infinite_and_nan_timestamps_import_without_hanging(db):
    items = json.loads('[{"id": "a", "title": "inf", "created_at": 1e400, "updated_at": NaN,'
                       ' "chat": {"history": {"currentId": "m", "messages": {"m":'
                       ' {"id": "m", "role": "user", "content": "x", "timestamp": 1e400}}}}}]')
    stats, _ = run(db, items)
    assert stats["imported"] == 1
    c = db.list_chats()[0]
    assert math.isfinite(c["created_at"]) and math.isfinite(c["updated_at"])
    assert math.isfinite(db.messages(c["id"])[0]["created_at"])


@pytest.mark.parametrize("item", [
    {"id": {"x": 1}, "title": ["t"], "chat": {"system": 5, "history": {"currentId": "m1",
     "messages": {"m1": {"id": 7, "role": "user", "content": "hi", "model": {"m": 1}}}}}},
    chat(content=[{"text": 5}, {"text": "ok"}, "junk"]),
    chat(files=[{"url": "data:image/png;base64,abc"}, {"name": 5, "content_type": []},
                "junk", {"url": {"x": 1}}]),
    chat(files="not a list"),
])
def test_wrong_types_do_not_crash(db, item):
    stats, _ = run(db, [item])
    assert stats["imported"] == 1 and stats["failed"] == 0
    assert db.list_chats()[0]["title"] in ("t", "Untitled")


@pytest.mark.parametrize("history", [
    [1, 2], "text", {"currentId": ["x"], "messages": {"m1": {"id": "m1", "role": "user",
     "content": "a", "parentId": ["loop"]}, "m2": "junk"}},
    {"messages": {"a": {"id": "a", "role": "user", "content": "x", "timestamp": "late"},
                  "b": {"id": "b", "role": "user", "content": "y", "timestamp": 5}}},
])
def test_odd_history_shapes_do_not_crash(db, history):
    item = {"id": "c", "title": "t", "chat": {"history": history}}
    assert isinstance(openwebui.active_branch(item), list)       # used by import --list too
    run(db, [item])


def test_a_bad_chat_is_skipped_whole_and_the_rest_imported(db, monkeypatch):
    real = openwebui.from_bytes

    def explode(name, data, mime=None):
        if name == "boom":
            raise RuntimeError("unexpected")
        return real(name, data, mime)

    monkeypatch.setattr(openwebui, "from_bytes", explode)
    bad = chat("bad", "bad chat", files=[{"name": "boom", "url": "data:text/plain,x"}])
    stats, logs = run(db, [chat("ok1", "first"), bad, chat("ok2", "last")])
    assert stats["imported"] == 2 and stats["failed"] == 1
    assert sorted(c["title"] for c in db.list_chats()) == ["first", "last"]   # nothing half-done
    assert any("bad chat" in line and "skipped" in line for line in logs)


def test_failed_update_leaves_the_existing_chat_untouched(db, monkeypatch):
    run(db, [chat("c1", "original")])
    cid = db.list_chats()[0]["id"]
    monkeypatch.setattr(openwebui, "from_bytes",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    bad = chat("c1", "replacement", files=[{"name": "f", "url": "data:text/plain,x"}])
    stats, _ = run(db, [bad], update=True)
    assert stats["failed"] == 1
    assert db.get_chat(cid)["title"] == "original"
    assert [m["content"] for m in db.messages(cid)] == ["hi"]


def test_memories_with_wrong_types_are_skipped(db):
    stats = openwebui.import_memories(db, [{"id": 5, "content": "a"}, {"id": "x", "content": 7},
                                           {"id": "y", "content": " fine "}])
    assert stats == {"imported": 1, "skipped": 2}
    assert [m["content"] for m in db.memories(all_chats=True)] == ["fine"]
