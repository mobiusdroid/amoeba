"""Deleting a message from an imported chat also removes it from the chat's stored
original JSON (chats.raw), which is kept inside amoeba's database for exports."""

from __future__ import annotations

import json

import pytest

from amoeba import openwebui
from amoeba.db import DB


def _msg(mid, parent, children, role, content):
    return {"id": mid, "parentId": parent, "childrenIds": children, "role": role,
            "content": content, "timestamp": 1700000000}


def _item(**extra_body):
    msgs = {
        "u1": _msg("u1", None, ["a1"], "user", "first question"),
        "a1": _msg("a1", "u1", ["u2", "u2b"], "assistant", "first answer"),
        "u2": _msg("u2", "a1", ["a2", "a2b"], "user", "PRIVATE QUESTION"),
        "a2": _msg("a2", "u2", [], "assistant", "PRIVATE ANSWER"),
        "a2b": _msg("a2b", "u2", [], "assistant", "PRIVATE OTHER ANSWER"),   # a regenerated reply
        "u2b": _msg("u2b", "a1", [], "user", "an edited question"),           # a sibling branch
    }
    body = {"title": "t", "history": {"currentId": "a2", "messages": msgs},
            "messages": [msgs[k] for k in ("u1", "a1", "u2", "a2")], **extra_body}
    return {"id": "c1", "title": "t", "created_at": 1700000000, "chat": body}


@pytest.fixture
def imported(tmp_path):
    db = DB(tmp_path / "chat.db")
    openwebui.import_chats(db, [_item()], None, log=lambda *a: None)
    chat = db.list_chats()[0]["id"]
    yield db, chat
    db.close()


def _raw(db, chat) -> dict:
    return json.loads(db.get_chat(chat)["raw"])


def _undo_last_exchange(db, chat):
    for m in db.messages(chat)[-2:]:
        db.delete_message(m["id"])


def test_deleted_messages_leave_the_stored_original(imported):
    db, chat = imported
    _undo_last_exchange(db, chat)
    raw = json.dumps(_raw(db, chat))
    assert "PRIVATE" not in raw                   # the replies below it went too
    body = _raw(db, chat)["chat"]
    msgs = body["history"]["messages"]
    assert set(msgs) == {"u1", "a1", "u2b"}       # the sibling branch is kept
    assert msgs["a1"]["childrenIds"] == ["u2b"]
    assert body["history"]["currentId"] == "a1"
    assert [m["id"] for m in body["messages"]] == ["u1", "a1"]
    assert body["title"] == "t"


def test_export_after_deleting(imported):
    db, chat = imported
    _undo_last_exchange(db, chat)
    out = json.dumps(openwebui.export_chat(db, chat))
    assert "PRIVATE" not in out and "first answer" in out and "an edited question" in out


def test_deleted_text_is_gone_from_the_file(tmp_path):
    path = tmp_path / "chat.db"
    db = DB(path)
    openwebui.import_chats(db, [_item()], None, log=lambda *a: None)
    chat = db.list_chats()[0]["id"]
    db.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    _undo_last_exchange(db, chat)
    db.close()
    assert b"PRIVATE" not in path.read_bytes()


def test_retry_keeps_the_question(imported):
    db, chat = imported
    db.delete_message(db.messages(chat)[-1]["id"])        # what /retry does
    msgs = _raw(db, chat)["chat"]["history"]["messages"]
    assert "u2" in msgs and "a2" not in msgs and "a2b" in msgs
    assert msgs["u2"]["childrenIds"] == ["a2b"]


def test_messages_written_in_amoeba_leave_the_original_alone(imported):
    db, chat = imported
    before = db.get_chat(chat)["raw"]
    mid = db.add_message(chat, "user", "typed in amoeba")
    db.delete_message(mid)
    assert db.get_chat(chat)["raw"] == before


def test_chats_created_in_amoeba(tmp_path):
    db = DB(tmp_path / "chat.db")
    chat = db.create_chat("mine")
    mid = db.add_message(chat, "user", "hello")
    db.delete_message(mid)
    assert db.messages(chat) == [] and db.get_chat(chat)["raw"] is None
    db.close()


@pytest.mark.parametrize("raw", [
    "not json",
    "[1, 2]",
    json.dumps({"chat": {"history": "nope"}}),
    json.dumps({"chat": {"history": {"currentId": ["u2"], "messages": {
        "u2": {"id": "u2", "parentId": ["x"], "childrenIds": [["a"], {"b": 1}, "a2"]},
        "a2": {"id": "a2", "parentId": "u2"}, "odd": [1], "x": {"parentId": {"y": 1}}}},
        "messages": [None, 5, {"id": "u2"}, {"id": ["u2"]}]}}),
])
def test_odd_stored_originals_never_break_deleting(raw):
    result = openwebui.forget_message(raw, "u2")          # must not raise
    if result is not None:
        body = json.loads(result)["chat"]
        assert "u2" not in body["history"]["messages"]
        assert {"id": "u2"} not in body["messages"]


def test_undo_in_an_imported_chat_with_an_odd_original(tmp_path):
    db = DB(tmp_path / "chat.db")
    openwebui.import_chats(db, [_item()], None, log=lambda *a: None)
    chat = db.list_chats()[0]["id"]
    db.update_chat(chat, raw='{"chat": {"history": {"messages": {"a2": {"parentId": [1]}}}}}')
    _undo_last_exchange(db, chat)
    assert db.messages(chat)[-1]["content"] == "first answer"
    db.close()


def test_cycles_in_the_original_end():
    item = _item()
    msgs = item["chat"]["history"]["messages"]
    msgs["u1"]["parentId"] = "a2"                         # a loop: u1 -> ... -> a2 -> u1
    out = json.loads(openwebui.forget_message(json.dumps(item), "u2"))
    assert set(out["chat"]["history"]["messages"]) <= {"u1", "a1", "u2b"}
