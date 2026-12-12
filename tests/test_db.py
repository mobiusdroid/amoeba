"""SQLite storage."""

from __future__ import annotations

import json
import sqlite3

import pytest

from conftest import PNG

from amoeba.db import DB, MIGRATIONS, load_meta


def test_schema_version_and_reopen(tmp_path):
    """A new database gets the latest schema, and reopening it keeps the data."""
    path = tmp_path / "sub" / "chat.db"            # parent directory is created
    d = DB(path)
    assert d.con.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS) + 1
    chat_id = d.create_chat("kept")
    d.close()
    d = DB(path)                                  # reopening must not re-run migrations
    assert d.get_chat(chat_id)["title"] == "kept"
    d.close()


def test_migrates_a_version_1_database(tmp_path):
    """A version 1 database is upgraded with its data kept."""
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
    """Messages come back in order with their fields, and adding one marks the chat changed."""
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
    """Adding a message with touch=False leaves the chat's updated time alone."""
    chat_id = db.create_chat(created_at=100.0)
    db.add_message(chat_id, "user", "old", created_at=50.0, touch=False)
    assert db.get_chat(chat_id)["updated_at"] == 100.0


def test_duplicate_uuids_get_replaced(db):
    """A uuid that is already taken is replaced by a new one."""
    a = db.create_chat(uuid="same")
    b = db.create_chat(uuid="same")
    assert db.get_chat(a)["uuid"] == "same" and db.get_chat(b)["uuid"] != "same"


def test_delete_chat_cascades(db):
    """Deleting a chat deletes its messages, attachments, memories and suggestions."""
    chat_id = db.create_chat()
    mid = db.add_message(chat_id, "user", "x")
    db.add_attachment(mid, "image", "a.png", "image/png", data=PNG)
    db.add_memory("chat only", chat_id=chat_id)
    db.add_suggestion(chat_id, "suggested")
    db.delete_chat(chat_id)
    for table in ("messages", "attachments", "memories", "memory_suggestions"):
        assert db.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table


def test_attachments_grouped_by_message(db):
    """Attachments are grouped by message, in the order they were added."""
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
    """Chats are listed most recently changed first, and found by title."""
    a = db.create_chat("Tea notes", updated_at=1.0)
    b = db.create_chat("Coffee", updated_at=2.0)
    db.add_message(a, "user", "x", touch=False)
    listed = db.list_chats()
    assert [c["id"] for c in listed] == [b, a] and listed[1]["n"] == 1
    assert len(db.list_chats(limit=1)) == 1
    assert [c["id"] for c in db.find_chats_by_title("tea")] == [a]


def test_search(db):
    """Search finds messages by words, survives quotes, and forgets deleted messages."""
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
    """Memories can be changed and deleted; deleting twice reports False."""
    mid = db.add_memory("first")
    db.update_memory(mid, "changed")
    assert db.get_memory(mid)["content"] == "changed"
    assert db.delete_memory(mid) is True
    assert db.delete_memory(mid) is False


def test_summary_set_and_clear(db):
    """A summary can be set with its coverage and cleared again."""
    chat_id = db.create_chat()
    db.set_summary(chat_id, "s", 7)
    c = db.get_chat(chat_id)
    assert (c["summary"], c["summary_upto_id"]) == ("s", 7) and c["summary_updated_at"]
    db.set_summary(chat_id, None, 7)
    c = db.get_chat(chat_id)
    assert (c["summary"], c["summary_upto_id"], c["summary_updated_at"]) == (None, 0, None)


def test_suggestions(db):
    """Memory suggestions are listed with their chat's title and can be removed."""
    chat_id = db.create_chat("My chat")
    db.add_suggestion(chat_id, "fact")
    db.add_suggestion(None, "global fact")
    rows = db.suggestions()
    assert [(r["content"], r["title"]) for r in rows] == [("fact", "My chat"), ("global fact", None)]
    db.delete_suggestion(rows[0]["id"])
    assert len(db.suggestions()) == 1


def test_state(db):
    """State values are stored as text, with a default for missing keys."""
    assert db.get_state("k", "default") == "default"
    db.set_state("k", 5)
    assert db.get_state("k") == "5"
    db.set_state("k", None)
    assert db.get_state("k") is None


def test_delete_messages_and_backup(db, tmp_path):
    """A backup keeps messages deleted afterwards from the database."""
    chat_id = db.create_chat()
    db.add_message(chat_id, "user", "x")
    db.backup(tmp_path / "copy.db")
    db.delete_messages(chat_id)
    assert db.messages(chat_id) == []
    copy = DB(tmp_path / "copy.db")
    assert [m["content"] for m in copy.messages(chat_id)] == ["x"]
    copy.close()


SECRETS = ("SECRETMSG", "secretmsg", "SECRETMEM", "SECRETCHAT")   # lowercase: search index


def _leftovers(*paths) -> set[str]:
    """Find which secret strings are still readable in files.

    Args:
        *paths: The files to look in; missing ones are skipped.

    Returns:
        The secrets found.
    """
    found = set()
    for p in paths:
        if p.exists():
            data = p.read_bytes().decode("latin-1")
            found |= {s for s in SECRETS if s in data}
    return found


def _add_secrets(d: DB) -> int:
    """Add a chat, message and memory holding secret strings, checkpointed into the file.

    Args:
        d: The database.

    Returns:
        The chat's id.
    """
    chat = d.create_chat("SECRETCHAT title")
    d.add_message(chat, "user", "my pin is SECRETMSG " + "pad " * 300)
    d.add_memory("SECRETMEM lives at 12 Example St")
    d.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")   # as if written long ago
    return chat


def test_deleted_text_is_gone_from_the_file_and_backups(tmp_path):
    """Deleted chats and memories leave no text in the file, its WAL or backups."""
    path = tmp_path / "chat.db"
    d = DB(path)
    keep = d.create_chat("kept")
    d.add_message(keep, "user", "ordinary words")
    chat = _add_secrets(d)
    d.delete_chat(chat)
    d.delete_memory(d.memories(all_chats=True)[0]["id"])
    d.backup(tmp_path / "backup.db")
    assert [r["chat_id"] for r in d.search("ordinary")] == [keep]   # search still works
    assert d.search("secretmsg") == []
    d.close()
    assert _leftovers(path, tmp_path / "chat.db-wal", tmp_path / "backup.db") == set()


def test_deleted_message_is_gone(tmp_path):
    """A deleted message leaves no text in the file."""
    path = tmp_path / "chat.db"
    d = DB(path)
    chat = d.create_chat("t")
    mid = d.add_message(chat, "user", "SECRETMSG " + "pad " * 300)
    d.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    d.delete_message(mid)
    d.close()
    assert _leftovers(path) == set()


def _old_database_with_deleted_text(path):
    """A version-2 database (before secure delete) whose deleted text is still in the file.

    Args:
        path: Where to create it.
    """
    d = DB(path)
    d.con.execute("PRAGMA secure_delete = OFF")
    with d.con:
        d.con.execute("INSERT INTO messages_fts(messages_fts, rank) VALUES ('secure-delete', 0)")
    chat = _add_secrets(d)
    d.delete_chat(chat)
    d.delete_memory(d.memories(all_chats=True)[0]["id"])
    d.con.execute("DROP TABLE input_history")      # added in version 4
    d.con.execute("PRAGMA user_version = 2")
    d.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    d.con.close()
    assert _leftovers(path) == set(SECRETS)         # the problem being fixed


def test_upgrading_scrubs_text_deleted_earlier(tmp_path):
    """Upgrading an old database scrubs text deleted before secure delete."""
    path = tmp_path / "chat.db"
    _old_database_with_deleted_text(path)
    d = DB(path)
    assert d.con.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS) + 1
    assert d.get_state("scrub_pending") is None
    d.close()
    assert _leftovers(path, tmp_path / "chat.db-wal") == set()


class _NoVacuum:
    """A connection whose VACUUM fails, as when another amoeba is using the file.

    Everything else is passed to the real connection.
    """
    def __init__(self, con):
        """Wrap a connection.

        Args:
            con: The real connection.
        """
        self._con = con

    def execute(self, sql, *args):
        """Run SQL on the real connection, failing for VACUUM.

        Args:
            sql: The statement.
            *args: Its parameters.

        Returns:
            The cursor.

        Raises:
            sqlite3.OperationalError: sql is VACUUM.
        """
        if sql == "VACUUM":
            raise sqlite3.OperationalError("database is locked")
        return self._con.execute(sql, *args)

    def __getattr__(self, name):
        """Pass any other attribute through to the real connection.

        Args:
            name: The attribute's name.

        Returns:
            The real connection's attribute.
        """
        return getattr(self._con, name)

    def __enter__(self):
        """Start a transaction on the real connection.

        Returns:
            What the real connection's __enter__ returns.
        """
        return self._con.__enter__()

    def __exit__(self, *exc):
        """End the transaction on the real connection.

        Args:
            *exc: The exception details, if any.

        Returns:
            What the real connection's __exit__ returns.
        """
        return self._con.__exit__(*exc)


def test_a_scrub_that_cannot_run_now_is_tried_again(tmp_path, monkeypatch):
    """A scrub that can't run now stays pending and runs at the next open."""
    path = tmp_path / "chat.db"
    _old_database_with_deleted_text(path)
    monkeypatch.setattr(DB, "_scrub", lambda self: None)     # the first open can't scrub
    d = DB(path)
    monkeypatch.undo()
    d.con = _NoVacuum(d.con)
    d._scrub()
    assert d.get_state("scrub_pending") == "1"
    d.con = d.con._con
    d.close()
    d = DB(path)                                               # the next open does it
    assert d.get_state("scrub_pending") is None
    d.close()
    assert _leftovers(path) == set()


def test_close_does_not_wait_for_other_readers(tmp_path):
    """Closing doesn't wait for another connection that is reading."""
    import time
    path = tmp_path / "chat.db"
    d = DB(path)
    d.add_memory("x")
    other = sqlite3.connect(path)
    other.execute("BEGIN")
    other.execute("SELECT * FROM memories").fetchall()   # holds a read snapshot
    start = time.monotonic()
    d.close()
    assert time.monotonic() - start < 5
    other.close()


def test_upgrading_a_version_3_database_adds_input_history(tmp_path):
    """Upgrading a version 3 database adds input history and keeps messages."""
    path = tmp_path / "chat.db"
    d = DB(path)
    chat = d.create_chat("kept")
    d.add_message(chat, "user", "still here")
    d.con.execute("DROP TABLE input_history")
    d.con.execute("PRAGMA user_version = 3")
    d.close()
    d = DB(path)
    assert d.con.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS) + 1
    assert [m["content"] for m in d.messages(chat)] == ["still here"]
    d.add_input(chat, "typed")
    assert d.inputs(chat) == ["typed"]
    d.close()


PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x01" * 40
SECRET_BRANCH = "ALTERNATE-BRANCH-TEXT-ONLY-IN-THE-STORED-ORIGINAL"


def _as_open_webui_left_it(path):
    """A version 4 database holding what an Open WebUI import stored.

    Args:
        path: Where to create it.

    Returns:
        The imported chat's id.
    """
    d = DB(path)
    chat = d.create_chat("imported", system_prompt="be kind", created_at=1_700_000_000)
    d.con.execute("UPDATE chats SET source = 'openwebui', source_id = 'c-1', raw = ?"
                  " WHERE id = ?", (json.dumps({"chat": {"history": {"messages": {
                      "alt": {"content": SECRET_BRANCH}}}}}), chat))
    m1 = d.add_message(chat, "user", "hello", meta={"source_id": "w-1"})
    m2 = d.add_message(chat, "assistant", "hi", model="gemma", reasoning="think",
                       meta={"source_id": "w-2", "usage": {"total_tokens": 5},
                             "finish_reason": "stop"})
    d.add_message(chat, "user", "continued in amoeba")          # written after the import
    d.add_attachment(m1, "image", "p.png", "image/png", data=PNG_BYTES,
                     meta={"openwebui_file": {"id": "f-1", "name": "p.png"}})
    d.add_attachment(m1, "text", "n.txt", "text/plain", text="file text")
    d.set_summary(chat, "the summary", m2)
    d.add_memory("likes tea")
    mem = d.add_memory("from webui", chat_id=chat, meta={"type": "context", "path": "x"})
    d.con.execute("UPDATE memories SET source = 'openwebui', source_id = 'mem-1' WHERE id = ?",
                  (mem,))
    gone = d.add_memory("deleted one")
    d.delete_memory(gone)
    d.con.execute("INSERT INTO state (key, value) VALUES ('deleted_memory:openwebui:old', '')")
    d.add_input(chat, "typed")
    d.con.execute("PRAGMA user_version = 4")
    d.con.commit()
    d.close()
    return chat


def _everything_you_use(d):
    """All content amoeba shows, sends or exports, for comparing before and after.

    Args:
        d: The database, or anything with a con attribute.

    Returns:
        The rows of chats, messages, attachments, memories and input history.
    """
    q = lambda sql: [tuple(r) for r in d.con.execute(sql).fetchall()]
    return (q("SELECT id, uuid, title, system_prompt, created_at, updated_at, summary,"
              " summary_upto_id, context_start_id FROM chats ORDER BY id"),
            q("SELECT id, uuid, chat_id, role, content, reasoning, model, created_at"
              " FROM messages ORDER BY id"),
            q("SELECT id, uuid, message_id, kind, name, mime, data, text FROM attachments"
              " ORDER BY id"),
            q("SELECT id, uuid, content, chat_id, created_at, updated_at FROM memories"
              " ORDER BY id"),
            q("SELECT chat_id, text FROM input_history ORDER BY id"))


def test_upgrade_to_5_changes_nothing_you_use(tmp_path):
    """Upgrading to version 5 leaves all content amoeba uses unchanged."""
    path = tmp_path / "chat.db"
    _as_open_webui_left_it(path)
    import sqlite3
    raw = sqlite3.connect(path)
    raw.row_factory = sqlite3.Row
    before = _everything_you_use(type("D", (), {"con": raw})())
    raw.close()
    d = DB(path)
    assert d.con.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS) + 1
    assert _everything_you_use(d) == before


def test_upgrade_to_5_clears_what_only_open_webui_used(tmp_path):
    """Upgrading to version 5 clears Open WebUI data and removes it from the file."""
    path = tmp_path / "chat.db"
    chat = _as_open_webui_left_it(path)
    d = DB(path)
    row = d.get_chat(chat)
    assert (row["raw"], row["source"], row["source_id"]) == (None, None, None)
    metas = [load_meta(m) for m in d.messages(chat)]
    assert metas == [{}, {"usage": {"total_tokens": 5}, "finish_reason": "stop"}, {}]
    assert [load_meta(a) for v in d.attachments_for_chat(chat).values() for a in v] == [{}, {}]
    mem = [m for m in d.memories(all_chats=True) if m["content"] == "from webui"][0]
    assert (mem["source"], mem["source_id"], mem["meta"]) == (None, None, None)
    keys = [r[0] for r in d.con.execute("SELECT key FROM state WHERE key LIKE 'deleted%'")]
    assert len(keys) == 1 and keys[0].startswith("deleted_memory_id:")   # yours are kept
    d.close()
    # Compacted afterwards: the alternate branch's text is gone from the file itself.
    assert SECRET_BRANCH.encode() not in path.read_bytes()
    wal = path.with_name(path.name + "-wal")
    assert not wal.exists() or SECRET_BRANCH.encode() not in wal.read_bytes()


def test_upgrade_to_5_on_odd_metadata(tmp_path):
    """Upgrading to version 5 leaves metadata that isn't a JSON object alone."""
    path = tmp_path / "chat.db"
    chat = _as_open_webui_left_it(path)
    import sqlite3
    con = sqlite3.connect(path)
    con.execute("UPDATE messages SET meta = 'not json' WHERE content = 'hello'")
    con.execute("UPDATE messages SET meta = '[1, 2]' WHERE content = 'hi'")
    con.commit()
    con.close()
    d = DB(path)                                     # no error; odd values are left alone
    assert [m["meta"] for m in d.messages(chat)][:2] == ["not json", "[1, 2]"]


def test_undo_no_longer_touches_anything_else(tmp_path):
    """Deleting a message with old Open WebUI metadata just deletes it."""
    d = DB(tmp_path / "chat.db")
    chat = d.create_chat("c")
    mid = d.add_message(chat, "user", "x", meta={"source_id": "w"})
    d.delete_message(mid)
    assert d.messages(chat) == []


def test_transaction_saves_all_or_nothing(tmp_path):
    """A transaction saves everything or nothing, nests, and saves for other connections."""
    db = DB(tmp_path / "t.db")
    with pytest.raises(RuntimeError):
        with db.transaction():
            cid = db.create_chat("half")
            db.add_message(cid, "user", "hi")
            raise RuntimeError
    assert db.list_chats() == []
    with db.transaction():
        cid = db.create_chat("whole")
        with db.transaction():                     # nested: part of the outer one
            db.add_message(cid, "user", "hi")
    other = DB(tmp_path / "t.db")                  # saved: another connection sees it
    assert [c["title"] for c in other.list_chats()] == ["whole"]
    db.create_chat("after")                        # outside one, each change saves at once
    assert len(other.list_chats()) == 2
