"""SQLite storage: chats, messages, attachments, memories. One file, easy to back up."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
import uuid as _uuid
from pathlib import Path

from amoeba.private import open_private, private_dir, private_file

SCHEMA = """
CREATE TABLE chats (
    id INTEGER PRIMARY KEY,
    uuid TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL DEFAULT '',
    system_prompt TEXT,                       -- NULL = use config default
    context_start_id INTEGER NOT NULL DEFAULT 0,  -- first message id sent to the model
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    source TEXT,                              -- unused (was: where an import came from)
    source_id TEXT,                           -- unused
    raw TEXT,                                 -- unused (was: the imported original JSON)
    UNIQUE (source, source_id)
);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY,
    uuid TEXT NOT NULL UNIQUE,
    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    reasoning TEXT,
    model TEXT,
    created_at REAL NOT NULL,
    meta TEXT
);
CREATE INDEX messages_chat ON messages(chat_id, id);
CREATE TABLE attachments (
    id INTEGER PRIMARY KEY,
    uuid TEXT NOT NULL UNIQUE,
    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,                       -- 'image' or 'text'
    name TEXT,
    mime TEXT,
    data BLOB,                                -- image bytes (NULL if unavailable)
    text TEXT,                                -- extracted text for text/pdf files
    meta TEXT
);
CREATE INDEX attachments_msg ON attachments(message_id);
CREATE TABLE memories (
    id INTEGER PRIMARY KEY,
    uuid TEXT NOT NULL UNIQUE,
    content TEXT NOT NULL,
    chat_id INTEGER REFERENCES chats(id) ON DELETE CASCADE,  -- NULL = global
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    source TEXT,                              -- unused (was: where an import came from)
    source_id TEXT,                           -- unused
    meta TEXT,
    UNIQUE (source, source_id)
);
CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT);

CREATE VIRTUAL TABLE messages_fts USING fts5(content, content='messages', content_rowid='id');
CREATE TRIGGER messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER messages_au AFTER UPDATE OF content ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
"""


# Each entry upgrades the schema by one version (index 0: version 1 -> 2, ...).
MIGRATIONS = [
    """
    ALTER TABLE chats ADD COLUMN summary TEXT;                 -- summary of older messages
    ALTER TABLE chats ADD COLUMN summary_upto_id INTEGER NOT NULL DEFAULT 0;  -- last message it covers
    ALTER TABLE chats ADD COLUMN summary_updated_at REAL;
    CREATE TABLE memory_suggestions (
        id INTEGER PRIMARY KEY,
        chat_id INTEGER REFERENCES chats(id) ON DELETE CASCADE,
        content TEXT NOT NULL,
        created_at REAL NOT NULL
    );
    """,
    # Before secure delete was turned on, deleted messages stayed in the search index;
    # rebuilding it from the messages that still exist drops them (VACUUM follows, below).
    """
    INSERT INTO messages_fts(messages_fts) VALUES ('rebuild');
    """,
    # Up-arrow history, per chat (it was a plain file shared by all chats). Deleting a chat
    # deletes what was typed in it; deleting a message (/undo) deletes the input that sent it.
    """
    CREATE TABLE input_history (
        id INTEGER PRIMARY KEY,
        chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
        message_id INTEGER REFERENCES messages(id) ON DELETE CASCADE,
        text TEXT NOT NULL,
        created_at REAL NOT NULL
    );
    CREATE INDEX input_history_chat ON input_history(chat_id, id);
    CREATE INDEX input_history_message ON input_history(message_id);
    """,
    # Open WebUI support was removed. Chats imported from it are ordinary chats; what only
    # that support used goes: the stored original JSON (a second copy of the conversation,
    # with every alternate branch), Open WebUI's ids and file references in the metadata,
    # and deletion records keyed by them. Nothing amoeba shows or sends changes. The columns
    # stay (unused): SQLite can't drop UNIQUE columns without rebuilding the tables. The
    # file is compacted afterwards, so the cleared text is gone from it.
    r"""
    UPDATE chats SET raw = NULL, source = NULL, source_id = NULL
        WHERE raw IS NOT NULL OR source IS NOT NULL OR source_id IS NOT NULL;
    UPDATE memories SET source = NULL, source_id = NULL
        WHERE source IS NOT NULL OR source_id IS NOT NULL;
    UPDATE messages SET meta = json_remove(meta, '$.source_id')
        WHERE json_valid(meta) AND json_type(meta, '$.source_id') IS NOT NULL;
    UPDATE attachments SET meta = json_remove(meta, '$.openwebui_file')
        WHERE json_valid(meta) AND json_type(meta, '$.openwebui_file') IS NOT NULL;
    UPDATE memories SET meta = json_remove(meta, '$.type', '$.path')
        WHERE json_valid(meta) AND (json_type(meta, '$.type') IS NOT NULL
                                    OR json_type(meta, '$.path') IS NOT NULL);
    UPDATE messages SET meta = NULL WHERE meta = '{}';
    UPDATE attachments SET meta = NULL WHERE meta = '{}';
    UPDATE memories SET meta = NULL WHERE meta = '{}';
    DELETE FROM state WHERE key LIKE 'deleted\_memory:%' ESCAPE '\';
    INSERT OR REPLACE INTO state (key, value) VALUES ('scrub_pending', '1');
    """,
]
SCRUB_VERSION = 3    # upgrading past this version scrubs what was deleted before it


def new_uuid() -> str:
    """Make a new random id.

    Returns:
        A UUID4 as a string.
    """
    return str(_uuid.uuid4())


def _dump(meta) -> str | None:
    """Encode a meta dict for storing.

    Args:
        meta: The metadata, or None.

    Returns:
        The JSON text, or None if meta is empty or None.
    """
    return json.dumps(meta) if meta else None


def load_meta(row) -> dict:
    """Decode a row's meta column.

    Args:
        row: A database row with a meta column.

    Returns:
        The metadata, or {} if there is none.
    """
    raw = row["meta"]
    return json.loads(raw) if raw else {}


class DB:
    """amoeba's SQLite database: chats, messages, attachments, memories and input history.

    Every change is saved at once unless it is made inside transaction(). Methods that
    return rows return sqlite3.Row objects, or None where one row is looked up and missing.

    Attributes:
        path: The database file.
        con: The SQLite connection.
    """

    def __init__(self, path: Path):
        """Open the database, creating it or upgrading its schema if needed.

        The file and its folder are made private to the user. If text deleted before secure
        delete was turned on may still be in the file, it is scrubbed.

        Args:
            path: The database file.
        """
        private_dir(path.parent)
        private_file(path)          # SQLite gives its -wal/-shm files the same permissions
        for extra in (path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
            if extra.exists():
                extra.chmod(0o600)
        self.path = path
        self._transaction = False
        self.con = sqlite3.connect(path, timeout=30)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        # Deleted chats, messages and memories are overwritten, not just marked as free
        # space: otherwise their text stays readable in the file and in every backup.
        self.con.execute("PRAGMA secure_delete = ON")
        self.con.execute("PRAGMA journal_mode = WAL")
        version = self.con.execute("PRAGMA user_version").fetchone()[0]
        if 0 < version < SCRUB_VERSION:
            self.set_state("scrub_pending", "1")
        if version == 0:
            self.con.executescript(SCHEMA)
            version = 1
            self.con.execute("PRAGMA user_version = 1")
        for i, script in enumerate(MIGRATIONS[version - 1:], start=version):
            self.con.executescript("BEGIN;" + script + f"PRAGMA user_version = {i + 1}; COMMIT;")
        self.con.commit()
        self._fts_secure_delete()
        if self.get_state("scrub_pending"):
            self._scrub()

    def _scrub(self):
        """Rewrite the file without its free space, which can hold text deleted before secure
        delete was on.

        If another amoeba has the file open it can't be done now; it is tried again next time.
        """
        try:
            self.con.execute("VACUUM")
        except sqlite3.OperationalError:
            return
        with self.con:
            self.con.execute("DELETE FROM state WHERE key = 'scrub_pending'")
        self.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def _fts_secure_delete(self):
        """Make the search index really remove the words of deleted messages.

        By default it only marks them deleted. Needs SQLite 3.44+; older versions go on without
        it.
        """
        row = self.con.execute(
            "SELECT v FROM messages_fts_config WHERE k = 'secure-delete'").fetchone()
        if row and row[0] == 1:
            return
        try:
            with self.con:
                self.con.execute(
                    "INSERT INTO messages_fts(messages_fts, rank) VALUES ('secure-delete', 1)")
        except sqlite3.OperationalError:
            pass

    def close(self):
        """Empty the write-ahead log and close the connection."""
        try:
            # Empty the write-ahead log, which can still hold copies of deleted pages. Don't
            # wait for other connections (background compaction, another amoeba) to finish.
            self.con.execute("PRAGMA busy_timeout = 100")
            self.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        self.con.close()

    @contextlib.contextmanager
    def _write(self):
        """Wrap one change: saved at once, or with the rest at the end of transaction().

        Yields:
            Nothing; the change is made inside the block.
        """
        if self._transaction:
            yield
            return
        with self.con:
            yield

    @contextlib.contextmanager
    def transaction(self):
        """Save the changes made inside together at the end, or none of them if anything goes
        wrong on the way (an error, Ctrl+C).

        Inside another transaction, it becomes part of that one.

        Yields:
            Nothing; the changes are made inside the block.
        """
        if self._transaction:
            yield
            return
        self._transaction = True
        try:
            with self.con:
                yield
        finally:
            self._transaction = False

    def _uuid_free(self, table: str, value: str | None) -> str:
        """Use the given uuid unless another row in the table already has it.

        Args:
            table: The table to check.
            value: The uuid to use, or None.

        Returns:
            value if it is set and free, otherwise a new uuid.
        """
        if value and not self.con.execute(
            f"SELECT 1 FROM {table} WHERE uuid = ?", (value,)
        ).fetchone():
            return value
        return new_uuid()

    def create_chat(self, title="", system_prompt=None, *, uuid=None, created_at=None,
                    updated_at=None) -> int:
        """Create a chat.

        Args:
            title: The chat's title.
            system_prompt: The chat's own system prompt; None to use the config's.
            uuid: The chat's uuid, kept if no other chat has it; a new one if None.
            created_at: When it was created, as a Unix timestamp; now if None.
            updated_at: When it last changed; created_at if None.

        Returns:
            The new chat's id.
        """
        now = time.time()
        with self._write():
            cur = self.con.execute(
                "INSERT INTO chats (uuid, title, system_prompt, created_at, updated_at)"
                " VALUES (?,?,?,?,?)",
                (self._uuid_free("chats", uuid), title, system_prompt,
                 created_at or now, updated_at or created_at or now),
            )
        return cur.lastrowid

    def get_chat(self, chat_id: int):
        """Look up a chat by id.

        Args:
            chat_id: The chat's id.

        Returns:
            The chat's row, or None if there is no such chat.
        """
        return self.con.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()

    def find_chat_by_uuid(self, uuid: str):
        """Look up a chat by uuid.

        Args:
            uuid: The chat's uuid.

        Returns:
            The chat's row, or None if there is no such chat.
        """
        return self.con.execute("SELECT * FROM chats WHERE uuid = ?", (uuid,)).fetchone()

    def list_chats(self, limit: int | None = None):
        """List chats, most recently changed first.

        Args:
            limit: The most chats to list; all if None or 0.

        Returns:
            The chat rows, each with n, its number of messages.
        """
        sql = ("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS n"
               " FROM chats c ORDER BY c.updated_at DESC")
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.con.execute(sql).fetchall()

    def find_chats_by_title(self, text: str):
        """Find chats whose title contains some text.

        Args:
            text: The text to look for; % and _ work as SQL LIKE wildcards.

        Returns:
            The matching chat rows, most recently changed first.
        """
        return self.con.execute(
            "SELECT * FROM chats WHERE title LIKE ? ORDER BY updated_at DESC",
            (f"%{text}%",),
        ).fetchall()

    def update_chat(self, chat_id: int, **fields):
        """Change columns of a chat.

        Args:
            chat_id: The chat's id.
            **fields: The columns to set, with their new values. Names must be trusted, as
                they go into the SQL.
        """
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._write():
            self.con.execute(f"UPDATE chats SET {cols} WHERE id = ?", (*fields.values(), chat_id))

    def touch_chat(self, chat_id: int):
        """Mark a chat as changed now.

        Args:
            chat_id: The chat's id.
        """
        self.update_chat(chat_id, updated_at=time.time())

    def delete_chat(self, chat_id: int):
        """Delete a chat with its messages, attachments, chat-only memories and input history.

        Args:
            chat_id: The chat's id.
        """
        with self._write():
            self.con.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

    def message_count(self, chat_id: int) -> int:
        """Count a chat's messages.

        Args:
            chat_id: The chat's id.

        Returns:
            The number of messages.
        """
        return self.con.execute(
            "SELECT COUNT(*) FROM messages WHERE chat_id = ?", (chat_id,)
        ).fetchone()[0]

    def add_message(self, chat_id: int, role: str, content: str, *, reasoning=None,
                    model=None, meta=None, created_at=None, uuid=None, touch=True) -> int:
        """Add a message to a chat.

        Args:
            chat_id: The chat's id.
            role: "user", "assistant" or "system".
            content: The message text.
            reasoning: The model's reasoning text, or None.
            model: The model that wrote the reply, or None.
            meta: Extra metadata to store as JSON, or None.
            created_at: When it was written, as a Unix timestamp; now if None.
            uuid: The message's uuid, kept if no other message has it; a new one if None.
            touch: Whether to mark the chat as changed now.

        Returns:
            The new message's id.
        """
        now = time.time()
        with self._write():
            cur = self.con.execute(
                "INSERT INTO messages (uuid, chat_id, role, content, reasoning, model,"
                " created_at, meta) VALUES (?,?,?,?,?,?,?,?)",
                (self._uuid_free("messages", uuid), chat_id, role, content, reasoning,
                 model, created_at or now, _dump(meta)),
            )
            if touch:
                self.con.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
        return cur.lastrowid

    def messages(self, chat_id: int):
        """Get a chat's messages, oldest first.

        Args:
            chat_id: The chat's id.

        Returns:
            The message rows.
        """
        return self.con.execute(
            "SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,)
        ).fetchall()

    def delete_message(self, message_id: int):
        """Delete a message with its attachments and the input that sent it.

        Args:
            message_id: The message's id.
        """
        with self._write():
            self.con.execute("DELETE FROM messages WHERE id = ?", (message_id,))

    def add_attachment(self, message_id: int, kind: str, name: str, mime: str, *,
                       data: bytes | None = None, text: str | None = None, meta=None) -> int:
        """Add an attachment to a message.

        Args:
            message_id: The message's id.
            kind: "image" or "text".
            name: The file name.
            mime: The MIME type.
            data: The image bytes, or None if the image is unavailable.
            text: The text, for text files and PDFs.
            meta: Extra metadata to store as JSON, or None.

        Returns:
            The new attachment's id.
        """
        with self._write():
            cur = self.con.execute(
                "INSERT INTO attachments (uuid, message_id, kind, name, mime, data, text, meta)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (new_uuid(), message_id, kind, name, mime, data, text, _dump(meta)),
            )
        return cur.lastrowid

    def attachments_for_chat(self, chat_id: int) -> dict[int, list]:
        """Get all attachments of a chat's messages.

        Args:
            chat_id: The chat's id.

        Returns:
            The attachment rows by message id, in the order they were added.
        """
        rows = self.con.execute(
            "SELECT a.* FROM attachments a JOIN messages m ON m.id = a.message_id"
            " WHERE m.chat_id = ? ORDER BY a.id",
            (chat_id,),
        ).fetchall()
        out: dict[int, list] = {}
        for r in rows:
            out.setdefault(r["message_id"], []).append(r)
        return out

    def memories(self, chat_id: int | None = None, *, all_chats=False):
        """Get the memories that apply to a chat, or all of them.

        Args:
            chat_id: The chat; None gives only the memories for all chats.
            all_chats: Return every memory, including other chats' own.

        Returns:
            The memory rows, oldest first.
        """
        if all_chats:
            return self.con.execute("SELECT * FROM memories ORDER BY id").fetchall()
        return self.con.execute(
            "SELECT * FROM memories WHERE chat_id IS NULL OR chat_id = ? ORDER BY id",
            (chat_id,),
        ).fetchall()

    def get_memory(self, memory_id: int):
        """Look up a memory by id.

        Args:
            memory_id: The memory's id.

        Returns:
            The memory's row, or None if there is no such memory.
        """
        return self.con.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()

    def add_memory(self, content: str, *, chat_id=None, created_at=None, updated_at=None,
                   uuid=None, meta=None) -> int:
        """Add a memory.

        Args:
            content: The memory's text.
            chat_id: The chat it belongs to; None for all chats.
            created_at: When it was created, as a Unix timestamp; now if None.
            updated_at: When it last changed; created_at if None.
            uuid: The memory's uuid, kept if no other memory has it; a new one if None.
            meta: Extra metadata to store as JSON, or None.

        Returns:
            The new memory's id.
        """
        now = time.time()
        with self._write():
            cur = self.con.execute(
                "INSERT INTO memories (uuid, content, chat_id, created_at, updated_at, meta)"
                " VALUES (?,?,?,?,?,?)",
                (self._uuid_free("memories", uuid), content, chat_id, created_at or now,
                 updated_at or created_at or now, _dump(meta)),
            )
        return cur.lastrowid

    def update_memory(self, memory_id: int, content: str):
        """Change a memory's text.

        Args:
            memory_id: The memory's id.
            content: The new text.
        """
        with self._write():
            self.con.execute(
                "UPDATE memories SET content = ?, updated_at = ? WHERE id = ?",
                (content, time.time(), memory_id),
            )

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a memory, remembering its uuid so an import doesn't bring it back.

        Args:
            memory_id: The memory's id.

        Returns:
            True if it was deleted, False if there is no such memory.
        """
        row = self.get_memory(memory_id)
        if not row:
            return False
        with self._write():
            # Remember deleted memories (their ids, not their text) so that importing an
            # older export doesn't bring them back.
            self.con.execute("INSERT OR IGNORE INTO state (key, value) VALUES (?, '')",
                             (f"deleted_memory_id:{row['uuid']}",))
            self.con.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return True

    def memory_id_was_deleted(self, uuid: str) -> bool:
        """Check whether a memory with this uuid was deleted here.

        Args:
            uuid: The memory's uuid.

        Returns:
            True if it was deleted.
        """
        return self.get_state(f"deleted_memory_id:{uuid}") is not None

    def find_memory_by_uuid(self, uuid: str):
        """Look up a memory by uuid.

        Args:
            uuid: The memory's uuid.

        Returns:
            The memory's row, or None if there is no such memory.
        """
        return self.con.execute("SELECT * FROM memories WHERE uuid = ?", (uuid,)).fetchone()

    def set_summary(self, chat_id: int, summary: str | None, upto_id: int):
        """Set or clear a chat's summary.

        Args:
            chat_id: The chat's id.
            summary: The summary; None or "" clears it.
            upto_id: The id of the last message the summary covers.
        """
        self.update_chat(chat_id, summary=summary or None, summary_upto_id=upto_id if summary else 0,
                         summary_updated_at=time.time() if summary else None)

    def add_suggestion(self, chat_id: int | None, content: str):
        """Queue a memory suggestion for /review.

        Args:
            chat_id: The chat it came from, or None.
            content: The suggested memory.
        """
        with self._write():
            self.con.execute(
                "INSERT INTO memory_suggestions (chat_id, content, created_at) VALUES (?,?,?)",
                (chat_id, content, time.time()),
            )

    def suggestions(self):
        """Get the queued memory suggestions, oldest first.

        Returns:
            The suggestion rows, each with the title of the chat it came from.
        """
        return self.con.execute(
            "SELECT s.*, c.title FROM memory_suggestions s LEFT JOIN chats c ON c.id = s.chat_id"
            " ORDER BY s.id"
        ).fetchall()

    def delete_suggestion(self, suggestion_id: int):
        """Remove a memory suggestion from the queue.

        Args:
            suggestion_id: The suggestion's id.
        """
        with self._write():
            self.con.execute("DELETE FROM memory_suggestions WHERE id = ?", (suggestion_id,))

    def delete_messages(self, chat_id: int):
        """Delete all of a chat's messages, keeping the chat.

        Args:
            chat_id: The chat's id.
        """
        with self._write():
            self.con.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))

    def add_input(self, chat_id: int, text: str) -> int:
        """Store a line typed in a chat, for Up-arrow recall.

        Args:
            chat_id: The chat's id.
            text: What was typed.

        Returns:
            The new input's id.
        """
        with self._write():
            cur = self.con.execute(
                "INSERT INTO input_history (chat_id, text, created_at) VALUES (?,?,?)",
                (chat_id, text, time.time()))
        return cur.lastrowid

    def link_input(self, input_id: int, message_id: int):
        """Tie an input to the message it sent, so deleting the message deletes it too.

        Args:
            input_id: The input's id.
            message_id: The message's id.
        """
        with self._write():
            self.con.execute("UPDATE input_history SET message_id = ? WHERE id = ?",
                             (message_id, input_id))

    def inputs(self, chat_id: int) -> list[str]:
        """Get what was typed in a chat, most recent first.

        Args:
            chat_id: The chat's id.

        Returns:
            The typed texts.
        """
        return [r[0] for r in self.con.execute(
            "SELECT text FROM input_history WHERE chat_id = ? ORDER BY id DESC", (chat_id,))]

    def trim_inputs(self, chat_id: int, keep: int):
        """Delete all but a chat's most recent inputs.

        Args:
            chat_id: The chat's id.
            keep: How many inputs to keep.
        """
        with self._write():
            self.con.execute(
                "DELETE FROM input_history WHERE chat_id = ? AND id NOT IN"
                " (SELECT id FROM input_history WHERE chat_id = ? ORDER BY id DESC LIMIT ?)",
                (chat_id, chat_id, keep))

    def delete_inputs(self):
        """Delete the input history of every chat."""
        with self._write():
            self.con.execute("DELETE FROM input_history")

    def search(self, text: str, limit: int = 20):
        """Search all messages for words.

        Each word is searched as a quoted phrase, so search syntax in the text has no effect.

        Args:
            text: The words to look for.
            limit: The most results to return.

        Returns:
            The best matches, each with chat_id, title, role, message_id and a snippet with
            the words in [brackets]; [] if text has no words.
        """
        query = " ".join('"' + t.replace('"', '""') + '"' for t in text.split())
        if not query:
            return []
        return self.con.execute(
            "SELECT m.chat_id, c.title, m.role, m.id AS message_id,"
            " snippet(messages_fts, 0, '[', ']', ' … ', 12) AS snippet"
            " FROM messages_fts JOIN messages m ON m.id = messages_fts.rowid"
            " JOIN chats c ON c.id = m.chat_id"
            " WHERE messages_fts MATCH ? ORDER BY rank LIMIT ?",
            (query, limit),
        ).fetchall()

    def get_state(self, key: str, default=None):
        """Read a value from the state table.

        Args:
            key: The key.
            default: What to return if the key isn't there.

        Returns:
            The stored text, or default.
        """
        row = self.con.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_state(self, key: str, value):
        """Store a value in the state table.

        Args:
            key: The key.
            value: The value, stored as text; None stores NULL.
        """
        with self._write():
            self.con.execute(
                "INSERT INTO state (key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, None if value is None else str(value)),
            )

    def backup(self, dest: Path):
        """Copy the database to dest.

        SQLite can only write a file by name, so the copy is made in amoeba's own private
        folder first and then written to dest with open_private (never through a link, never
        half-written): the destination may be a shared folder where its name can be swapped
        for a link at any moment.

        Args:
            dest: The file to write.

        Raises:
            UnsafeTarget: dest is a symbolic link.
        """
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".backup-", suffix=".db")
        os.close(fd)
        try:
            target = sqlite3.connect(tmp)
            try:
                self.con.backup(target)
            finally:
                target.close()
            with open(tmp, "rb") as src, open_private(dest, "wb") as out:
                shutil.copyfileobj(src, out)
        finally:
            for leftover in (tmp, tmp + "-journal"):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(leftover)
