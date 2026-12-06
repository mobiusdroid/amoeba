"""Compaction: parsing the model's reply, and running it against a fake server."""

from __future__ import annotations

import json
import threading

import httpx
import pytest
from conftest import FakeClient, add_turns

from amoeba import compaction
from amoeba.client import ServerError
from amoeba.config import Config
from amoeba.context import Estimator, build

N_CTX = 8192
REPLY = "SUMMARY:\n- we talked about tea\nNEW MEMORIES:\n- likes green tea\n- lives in Ohio"


# -- parse -----------------------------------------------------------------------------

@pytest.mark.parametrize("text, summary, memories", [
    (REPLY, "- we talked about tea", ["likes green tea", "lives in Ohio"]),
    ("SUMMARY:\nshort\nNEW MEMORIES:\nNONE", "short", []),
    ("SUMMARY:\nshort\nNEW MEMORIES:\n- NONE", "short", []),
    ("**SUMMARY:**\nbold heads\n\n**NEW MEMORIES:**\n* starred item", "bold heads", ["starred item"]),
    ("## SUMMARY\nmd heads\n## NEW MEMORIES\n- x", "md heads", ["x"]),
    ("summary:\nlower case\nnew memories:\n- y", "lower case", ["y"]),
    ("no headings at all, just text", "no headings at all, just text", []),
    ("SUMMARY:\nonly a summary", "only a summary", []),
    ("", "", []),
])
def test_parse(text, summary, memories):
    assert compaction.parse(text) == (summary, memories)


def test_parse_keeps_summary_bullets_that_mention_memories():
    s, m = compaction.parse("SUMMARY:\n- talked about new memories of school\nNEW MEMORIES:\nNONE")
    assert "new memories of school" in s and m == []


# -- run: the normal path ----------------------------------------------------------------

def run(cfg, db, client, chat_id, **kw):
    return compaction.run(cfg, db, client, chat_id, Estimator(), N_CTX, **kw)


def test_normal_compaction_reuses_the_cached_prompt(db, cfg):
    """No gap: the request is exactly the normal prompt plus one instruction, so the
    server can reuse its cache and only has to write the summary."""
    chat_id = db.create_chat()
    add_turns(db, chat_id, 6)
    normal = build(cfg, db, chat_id, N_CTX, Estimator()).messages
    client = FakeClient(REPLY)
    res = run(cfg, db, client, chat_id)
    assert res.ok, res.message
    sent = client.calls[0]["messages"]
    assert json.dumps(sent[:-1]) == json.dumps(normal)
    assert sent[-1]["role"] == "user" and sent[-1]["content"].startswith("[Compaction request")
    assert len(client.calls) == 1


def test_normal_compaction_saves_summary_and_moves_start(db, cfg):
    chat_id = db.create_chat()
    ids = add_turns(db, chat_id, 6, size=400)
    cfg.compact_keep = 0.05                                   # keep only the last exchange or so
    res = run(cfg, db, FakeClient(REPLY), chat_id)
    chat = db.get_chat(chat_id)
    assert chat["summary"] == "- we talked about tea"
    assert chat["summary_upto_id"] == ids[-1]
    assert chat["context_start_id"] > ids[0]
    assert res.summarized > 0
    assert db.messages(chat_id)[res.summarized]["id"] == chat["context_start_id"]


def test_memory_suggestions_are_queued_and_deduplicated(db, cfg):
    chat_id = db.create_chat()
    add_turns(db, chat_id, 3)
    db.add_memory("Likes green tea")                          # already known (case ignored)
    res = run(cfg, db, FakeClient(REPLY), chat_id)
    assert res.suggestions == ["lives in Ohio"]
    assert [s["content"] for s in db.suggestions()] == ["lives in Ohio"]
    res = run(cfg, db, FakeClient(REPLY), chat_id)            # same reply again
    assert res.suggestions == []
    assert len(db.suggestions()) == 1


def test_nothing_to_compact(db, cfg):
    chat_id = db.create_chat()
    client = FakeClient(REPLY)
    res = run(cfg, db, client, chat_id)
    assert not res.ok and client.calls == []


# -- run: failures leave the chat alone -------------------------------------------------

def _snapshot(db, chat_id):
    c = db.get_chat(chat_id)
    return c["summary"], c["summary_upto_id"], c["context_start_id"], len(db.suggestions())


@pytest.mark.parametrize("reply, expect", [
    ("", "empty summary"),
    ("NEW MEMORIES:\n- only memories", "empty summary"),
    (ServerError("HTTP 500: boom"), "compaction failed: HTTP 500: boom"),
    (httpx.ConnectError("refused"), "compaction failed: refused"),
])
def test_failures_change_nothing(db, cfg, reply, expect):
    chat_id = db.create_chat()
    add_turns(db, chat_id, 4)
    before = _snapshot(db, chat_id)
    res = run(cfg, db, FakeClient(reply), chat_id)
    assert not res.ok and expect in res.message
    assert _snapshot(db, chat_id) == before


def test_cancel_changes_nothing(db, cfg):
    chat_id = db.create_chat()
    add_turns(db, chat_id, 4)
    before = _snapshot(db, chat_id)
    cancel = threading.Event()
    cancel.set()
    res = run(cfg, db, FakeClient(REPLY), chat_id, cancel=cancel)
    assert not res.ok and "cancelled" in res.message
    assert _snapshot(db, chat_id) == before


def test_progress_is_reported(db, cfg):
    chat_id = db.create_chat()
    add_turns(db, chat_id, 2)
    seen = []
    run(cfg, db, FakeClient(REPLY), chat_id, progress=seen.append)
    assert any("reading" in s for s in seen) and any("writing summary" in s for s in seen)


# -- run: gaps (messages neither summarized nor sent) ------------------------------------

def _chat_with_gap(db):
    """Summary covers the first 2 exchanges, the context starts at exchange 4:
    exchange 3 (messages 4-5) is the gap."""
    chat_id = db.create_chat()
    ids = add_turns(db, chat_id, 6)
    db.set_summary(chat_id, "old summary", ids[3])
    db.update_chat(chat_id, context_start_id=ids[6])
    return chat_id, ids


def test_gap_is_summarized_in_one_pass_when_it_fits(db, cfg):
    chat_id, ids = _chat_with_gap(db)
    client = FakeClient(REPLY)
    res = run(cfg, db, client, chat_id)
    assert res.ok and len(client.calls) == 1
    sent = json.dumps(client.calls[0]["messages"])
    assert "question 2" in sent                    # the gap is included
    assert "question 1" not in sent                # already in the summary
    assert "old summary" in sent                   # merged into the new one
    chat = db.get_chat(chat_id)
    assert chat["summary_upto_id"] == ids[-1] and chat["summary"] == "- we talked about tea"


def test_large_gap_is_summarized_in_chunks(db):
    cfg = Config(context_limit=1200, reply_reserve=100, summary_words=50)
    chat_id = db.create_chat()
    ids = add_turns(db, chat_id, 12, size=300)       # ~100 tokens per message
    db.update_chat(chat_id, context_start_id=ids[-2])  # everything before the last exchange is a gap
    replies = [f"SUMMARY:\npart {i}\nNEW MEMORIES:\nNONE" for i in range(20)]
    client = FakeClient(*replies)
    res = run(cfg, db, client, chat_id)
    assert res.ok, res.message
    assert len(client.calls) > 2                     # several chunks, then the final pass
    for call in client.calls:
        assert Estimator().tokens(json.dumps(call["messages"])) < 1200
    assert db.get_chat(chat_id)["summary_upto_id"] == ids[-1]


def test_cancel_between_chunks_keeps_finished_parts(db):
    cfg = Config(context_limit=1200, reply_reserve=100, summary_words=50)
    chat_id = db.create_chat()
    ids = add_turns(db, chat_id, 12, size=300)
    db.update_chat(chat_id, context_start_id=ids[-2])
    cancel = threading.Event()

    class CancelAfterFirst(FakeClient):
        def stream_chat(self, messages, **extra):
            if self.calls:
                cancel.set()
            yield from super().stream_chat(messages, **extra)

    client = CancelAfterFirst(*[f"SUMMARY:\npart {i}\nNEW MEMORIES:\nNONE" for i in range(20)])
    res = run(cfg, db, client, chat_id, cancel=cancel)
    assert not res.ok and "1 part(s)" in res.message
    chat = db.get_chat(chat_id)
    assert chat["summary"] == "part 0" and 0 < chat["summary_upto_id"] < ids[-2]


# -- warm_cache ----------------------------------------------------------------------------

def test_warm_cache_sends_the_next_prompt_with_one_token(db, cfg):
    chat_id = db.create_chat()
    add_turns(db, chat_id, 2)
    client = FakeClient("x")
    compaction.warm_cache(cfg, db, client, chat_id, Estimator(), N_CTX)
    assert client.calls[0]["max_tokens"] == 1
    assert client.calls[0]["messages"] == build(cfg, db, chat_id, N_CTX, Estimator()).messages


def test_warm_cache_ignores_server_errors(db, cfg):
    chat_id = db.create_chat()
    add_turns(db, chat_id, 1)
    compaction.warm_cache(cfg, db, FakeClient(ServerError("down")), chat_id, Estimator(), N_CTX)
