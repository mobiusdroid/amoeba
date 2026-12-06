"""SQLite storage."""

from __future__ import annotations

import sqlite3

from conftest import PNG

from amoeba.db import DB, load_meta


def test_schema_version_and_reopen(tmp_path):
    path = tmp_path / "sub" / "chat.db"            # parent directory is created
    d = DB(path)
    assert d.con.execute("PRAGMA user_version").fetchone()[0] == 2
    chat_id = d.create_chat("kept")
    d.close()
    d = DB(path)                                  # reopening must not re-run migrations
    assert d.get_chat(chat_id)["title"] == "kept"
    d.close()


def test_migrates_a_version_1_database(tmp_path):
    from amoeba.db import SCHEMA
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.execute("PRAGMA user_version = 1")
    con.execute("INSERT INTO chats (uuid, title, created_at, updated_at) VALUES ('u', 'old', 1, 1)")
    con.commit()
    con.close()
    d = DB(path)
    chat = d.get_chat(1)
    assert chat["title"] == "old" and chat["summary"] is None and chat["summary_upto_id"] == 0
    assert d.suggestions() == []
    d.close()


def test_messages_in_order_and_chat_touched(db):
    chat_id = db.create_chat(created_at=100.0)
    assert db.get_chat(chat_id)["updated_at"] == 100.0
    db.add_message(chat_id, "user", "one")
    db.add_message(chat_id, "assistant", "two", model="m", meta={"k": 1}, reasoning="why")
    msgs = db.messages(chat_id)
    assert [m["content"] for m in msgs] == ["one", "two"]
    assert msgs[1]["model"] == "m" and load_meta(msgs[1]) == {"k": 1} and msgs[1]["reasoning"] == "why"
    assert load_meta(msgs[0]) == {}
    assert db.get_chat(chat_id)["updated_at"] > 100.0
    assert db.message_count(chat_id) == 2


def test_imported_messages_do_not_touch_chat(db):
    chat_id = db.create_chat(created_at=100.0)
    db.add_message(chat_id, "user", "old", created_at=50.0, touch=False)
    assert db.get_chat(chat_id)["updated_at"] == 100.0


def test_duplicate_uuids_get_replaced(db):
    a = db.create_chat(uuid="same")
    b = db.create_chat(uuid="same")
    assert db.get_chat(a)["uuid"] == "same" and db.get_chat(b)["uuid"] != "same"


def test_delete_chat_cascades(db):
    chat_id = db.create_chat()
    mid = db.add_message(chat_id, "user", "x")
    db.add_attachment(mid, "image", "a.png", "image/png", data=PNG)
    db.add_memory("chat only", chat_id=chat_id)
    db.add_suggestion(chat_id, "suggested")
    db.delete_chat(chat_id)
    for table in ("messages", "attachments", "memories", "memory_suggestions"):
        assert db.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table


def test_attachments_grouped_by_message(db):
    chat_id = db.create_chat()
    m1 = db.add_message(chat_id, "user", "a")
    m2 = db.add_message(chat_id, "user", "b")
    db.add_attachment(m1, "image", "1.png", "image/png", data=PNG)
    db.add_attachment(m1, "text", "1.txt", "text/plain", text="t")
    db.add_attachment(m2, "text", "2.txt", "text/plain", text="u")
    atts = db.attachments_for_chat(chat_id)
    assert [a["name"] for a in atts[m1]] == ["1.png", "1.txt"]
    assert [a["name"] for a in atts[m2]] == ["2.txt"]
    assert atts[m1][0]["data"] == PNG
    assert db.attachments_for_chat(db.create_chat()) == {}


def test_list_and_find_chats(db):
    a = db.create_chat("Tea notes", updated_at=1.0)
    b = db.create_chat("Coffee", updated_at=2.0)
    db.add_message(a, "user", "x", touch=False)
    listed = db.list_chats()
    assert [c["id"] for c in listed] == [b, a] and listed[1]["n"] == 1
    assert len(db.list_chats(limit=1)) == 1
    assert [c["id"] for c in db.find_chats_by_title("tea")] == [a]


def test_search(db):
    chat_id = db.create_chat("t")
    db.add_message(chat_id, "user", "the quick brown fox")
    db.add_message(chat_id, "assistant", "lazy dog")
    hits = db.search("brown fox")
    assert len(hits) == 1 and hits[0]["chat_id"] == chat_id and "[brown]" in hits[0]["snippet"]
    assert db.search("") == []
    assert db.search('quote " inside') == []       # quotes don't break the FTS query
    mid = db.messages(chat_id)[1]["id"]
    db.delete_message(mid)
    assert db.search("lazy") == []                 # index follows deletes


def test_memories_update_and_delete(db):
    mid = db.add_memory("first")
    db.update_memory(mid, "changed")
    assert db.get_memory(mid)["content"] == "changed"
    assert db.delete_memory(mid) is True
    assert db.delete_memory(mid) is False


def test_deleted_imported_memory_is_remembered(db):
    mid = db.add_memory("imported", source="openwebui", source_id="abc")
    assert db.find_memory_by_source("openwebui", "abc")["id"] == mid
    db.delete_memory(mid)
    assert db.memory_was_deleted("openwebui", "abc")
    assert not db.memory_was_deleted("openwebui", "other")


def test_summary_set_and_clear(db):
    chat_id = db.create_chat()
    db.set_summary(chat_id, "s", 7)
    c = db.get_chat(chat_id)
    assert (c["summary"], c["summary_upto_id"]) == ("s", 7) and c["summary_updated_at"]
    db.set_summary(chat_id, None, 7)
    c = db.get_chat(chat_id)
    assert (c["summary"], c["summary_upto_id"], c["summary_updated_at"]) == (None, 0, None)


def test_suggestions(db):
    chat_id = db.create_chat("My chat")
    db.add_suggestion(chat_id, "fact")
    db.add_suggestion(None, "global fact")
    rows = db.suggestions()
    assert [(r["content"], r["title"]) for r in rows] == [("fact", "My chat"), ("global fact", None)]
    db.delete_suggestion(rows[0]["id"])
    assert len(db.suggestions()) == 1


def test_state(db):
    assert db.get_state("k", "default") == "default"
    db.set_state("k", 5)
    assert db.get_state("k") == "5"
    db.set_state("k", None)
    assert db.get_state("k") is None


def test_delete_messages_and_backup(db, tmp_path):
    chat_id = db.create_chat()
    db.add_message(chat_id, "user", "x")
    db.backup(tmp_path / "copy.db")
    db.delete_messages(chat_id)
    assert db.messages(chat_id) == []
    copy = DB(tmp_path / "copy.db")
    assert [m["content"] for m in copy.messages(chat_id)] == ["x"]
    copy.close()
