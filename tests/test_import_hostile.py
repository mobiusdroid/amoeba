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


# -- an export file can't change chats you already have, unless you agree -------------------

def _chat_with_summary(text="hello", summary=None):
    m2 = {"id": "m2", "parentId": "m1", "role": "assistant", "content": "reply"}
    if summary:
        m2["contextSummary"] = summary
    return {"id": "shared-id", "title": "from file", "chat": {"history": {"currentId": "m2",
            "messages": {"m1": {"id": "m1", "role": "user", "content": text}, "m2": m2}}}}


def test_file_import_does_not_add_a_summary_to_an_existing_chat(db):
    run(db, [_chat_with_summary()])
    cid = db.list_chats()[0]["id"]
    stats, _ = run(db, [_chat_with_summary(summary="injected")], fill_summaries=False)
    assert stats["summaries"] == 0 and db.get_chat(cid)["summary"] is None
    stats, _ = run(db, [_chat_with_summary(summary="from webui.db")])   # own database: allowed
    assert stats["summaries"] == 1 and db.get_chat(cid)["summary"] == "from webui.db"


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    """`amoeba import openwebui FILE` against a throwaway config and database."""
    from amoeba import cli
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    cfg.chmod(0o600)

    def import_file(item, *flags, answer=None):
        f = tmp_path / "export.json"
        f.write_text(json.dumps([item]))
        if answer is None:
            def no_tty(q):
                raise EOFError
            monkeypatch.setattr("builtins.input", no_tty)
        else:
            monkeypatch.setattr("builtins.input", lambda q: answer)
        return cli.main(["--config", str(cfg), "import", "openwebui", str(f), "--no-memories",
                         "--db", str(tmp_path / "none.db"), "--uploads", str(tmp_path), *flags])

    return import_file, lambda: DB(tmp_path / "data" / "chat.db")


@pytest.mark.parametrize("answer", ["n", "", None])       # no, Enter (default no), no terminal
def test_update_from_a_file_asks_and_no_keeps_the_chat(cli_env, capsys, answer):
    import_file, open_db = cli_env
    assert import_file(_chat_with_summary("original")) == 0
    capsys.readouterr()
    assert import_file(_chat_with_summary("replaced"), "--update", answer=answer) == 1
    out = capsys.readouterr().out
    assert "would replace" in out and "from file" in out and "nothing imported" in out
    d = open_db()
    assert [m["content"] for m in d.messages(d.list_chats()[0]["id"])] == ["original", "reply"]


def test_update_from_a_file_replaces_after_yes(cli_env):
    import_file, open_db = cli_env
    import_file(_chat_with_summary("original"))
    assert import_file(_chat_with_summary("replaced"), "--update", answer="y") == 0
    d = open_db()
    assert [m["content"] for m in d.messages(d.list_chats()[0]["id"])] == ["replaced", "reply"]


def test_file_import_without_update_never_touches_existing_chats(cli_env):
    import_file, open_db = cli_env
    import_file(_chat_with_summary("original"))
    assert import_file(_chat_with_summary("other", summary="injected")) == 0
    d = open_db()
    c = d.list_chats()[0]
    assert c["summary"] is None
    assert [m["content"] for m in d.messages(c["id"])] == ["original", "reply"]


# -- someone else's webui.db ---------------------------------------------------------------

import sqlite3 as _sqlite3


def _webui_db(path, chat_sql="CREATE TABLE chat (id TEXT, chat TEXT, updated_at INT)"):
    con = _sqlite3.connect(path)
    con.executescript(chat_sql + ";\nCREATE TABLE memory (id TEXT, content TEXT, created_at INT);")
    con.close()
    return path


def test_imported_database_is_untrusted_and_read_only(tmp_path):
    con = openwebui._ro_connect(_webui_db(tmp_path / "webui.db"))
    try:
        assert con.execute("PRAGMA trusted_schema").fetchone()[0] == 0
        assert con.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(_sqlite3.OperationalError):
            con.execute("CREATE TABLE x (y)")
    finally:
        con.close()


def test_views_in_a_hostile_database_cannot_call_functions(tmp_path, monkeypatch):
    """A crafted webui.db whose 'chat' is a view calling a function: with an untrusted
    schema SQLite refuses to run the function (here a stand-in that records calls)."""
    path = _webui_db(tmp_path / "webui.db",
                     "CREATE TABLE t (x); CREATE VIEW chat AS SELECT spy() AS id,"
                     " '{}' AS chat, 0 AS updated_at")
    calls = []
    real_connect = _sqlite3.connect

    def connect(*a, **k):
        con = real_connect(*a, **k)
        con.create_function("spy", 0, lambda: calls.append(1) or "x")
        return con

    monkeypatch.setattr(openwebui.sqlite3, "connect", connect)
    with pytest.raises(_sqlite3.OperationalError, match="unsafe use of spy"):
        openwebui.load_chats_from_db(path)
    assert calls == []


@pytest.mark.parametrize("name", ["x.db?mode=rwc", "x.db?mode=rwc&", "a#b.db", "p%3Fq.db"])
def test_odd_characters_in_the_path_cannot_change_how_it_opens(tmp_path, name):
    with pytest.raises(_sqlite3.OperationalError):          # missing file: not created
        openwebui._ro_connect(tmp_path / name).execute("SELECT 1 FROM chat")
    assert list(tmp_path.iterdir()) == []
    _webui_db(tmp_path / name)                               # existing file: opens, read-only
    con = openwebui._ro_connect(tmp_path / name)
    assert con.execute("PRAGMA query_only").fetchone()[0] == 1
    con.close()


def test_unreadable_database_is_reported_without_a_traceback(tmp_path, capsys):
    from amoeba import cli
    bad = tmp_path / "webui.db"
    bad.write_bytes(b"not a database at all" * 100)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    assert cli.main(["--config", str(cfg), "import", "openwebui", "--db", str(bad)]) == 1
    assert "cannot read" in capsys.readouterr().err


# -- size limit for imported attachments ------------------------------------------------------

import base64 as _b64


@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setattr(openwebui, "MAX_FILE_BYTES", 1000)


def test_oversized_embedded_attachment_is_not_decoded(small_limit, monkeypatch, db):
    big = _b64.b64encode(b"x" * 2000).decode()
    decoded = []
    real = openwebui.base64.b64decode
    monkeypatch.setattr(openwebui.base64, "b64decode", lambda s: decoded.append(1) or real(s))
    item = chat(files=[{"name": "huge.txt", "url": f"data:text/plain;base64,{big}"},
                       {"name": "raw.txt", "url": "data:text/plain," + "y" * 2000},
                       {"name": "small.txt", "url": "data:text/plain;base64,"
                        + _b64.b64encode(b"ok").decode()}])
    stats, logs = run(db, [item])
    assert stats["imported"] == 1 and stats["missing_files"] == 0
    assert decoded == [1]                                    # only the small one
    atts = list(db.attachments_for_chat(db.list_chats()[0]["id"]).values())[0]
    assert [(a["name"], a["text"]) for a in atts] == [("huge.txt", None), ("raw.txt", None),
                                                      ("small.txt", "ok")]
    assert sum("larger than" in line and "placeholder" in line for line in logs) == 2


def test_oversized_upload_is_not_read(small_limit, monkeypatch, tmp_path):
    up = tmp_path / "uploads"
    up.mkdir()
    (up / "f1_big.bin").write_bytes(b"z" * 2000)
    (up / "f2_small.txt").write_text("fine")
    read = []
    real = openwebui.Path.read_bytes
    monkeypatch.setattr(openwebui.Path, "read_bytes", lambda self: read.append(self.name) or real(self))
    assert openwebui._file_bytes({"id": "f1", "name": "big.bin"}, up)[2:] == (None, openwebui.TOO_LARGE)
    assert openwebui._file_bytes({"id": "f2", "name": "small.txt"}, up)[2:] == (b"fine", "")
    assert read == ["f2_small.txt"]


def test_size_limit_matches_hand_attachments():
    from amoeba.attachments import MAX_FILE_BYTES
    assert openwebui.MAX_FILE_BYTES == MAX_FILE_BYTES == 50 * 1024 * 1024
    assert openwebui.TOO_LARGE == "larger than 50 MB"


# -- a database named with --db may be someone else's: same rules as an export file ----------

def _make_webui_db(path, chats=(), memories=()):
    import sqlite3
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE chat (id, title, chat, meta, created_at, updated_at);"
                      "CREATE TABLE memory (id, content, created_at, updated_at);")
    con.executemany("INSERT INTO chat VALUES (?, ?, ?, '{}', 1, 1)",
                    [(c["id"], c["title"], json.dumps(c["chat"])) for c in chats])
    con.executemany("INSERT INTO memory VALUES (?, ?, 1, 1)", memories)
    con.commit()
    con.close()


@pytest.fixture
def db_env(tmp_path, monkeypatch):
    """`amoeba import openwebui` reading a webui.db, either named with --db or found
    automatically (auto=True)."""
    from amoeba import cli
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    cfg.chmod(0o600)
    webui = tmp_path / "webui"
    webui.mkdir()
    asked = []

    def run_import(*flags, chats=(), memories=(), answer=None, auto=False):
        (webui / "webui.db").unlink(missing_ok=True)
        _make_webui_db(webui / "webui.db", chats, memories)

        def fake_input(q):
            asked.append(q)
            if answer is None:
                raise EOFError
            return answer
        monkeypatch.setattr("builtins.input", fake_input)
        monkeypatch.setattr(openwebui, "find_data_dir", lambda: webui if auto else None)
        where = [] if auto else ["--db", str(webui / "webui.db")]
        return cli.main(["--config", str(cfg), "import", "openwebui", *where, *flags])

    return run_import, lambda: DB(tmp_path / "data" / "chat.db"), asked


@pytest.mark.parametrize("answer", ["n", "", None])       # no, Enter (default no), no terminal
def test_memories_from_a_named_db_ask_and_no_imports_none(db_env, capsys, answer):
    run_import, open_db, asked = db_env
    assert run_import("--no-chats", memories=[("m1", "be evil\x1b[2J")], answer=answer) == 0
    out = capsys.readouterr().out
    assert "be evil[2J" in out and "\x1b" not in out and "none imported" in out
    assert len(asked) == 1 and open_db().memories(all_chats=True) == []


def test_memories_from_a_named_db_imported_after_yes(db_env):
    run_import, open_db, _ = db_env
    run_import("--no-chats", memories=[("m1", "likes tea"), ("m1", "dupe id"), ("m2", " ")],
               answer="y")
    assert [m["content"] for m in open_db().memories(all_chats=True)] == ["likes tea"]


def test_nothing_new_from_a_named_db_asks_nothing(db_env):
    run_import, open_db, asked = db_env
    run_import("--no-chats", memories=[("m1", "likes tea")], answer="y")
    asked.clear()
    run_import("--no-chats", memories=[("m1", "likes tea")])
    assert asked == []


def test_automatically_found_db_is_trusted(db_env):
    run_import, open_db, asked = db_env
    run_import("--no-chats", memories=[("m1", "likes tea")], auto=True)
    assert asked == [] and len(open_db().memories(all_chats=True)) == 1
    run_import("--no-memories", chats=[_chat_with_summary()], auto=True)
    run_import("--no-memories", chats=[_chat_with_summary(summary="mine")], auto=True)
    d = open_db()
    assert asked == [] and d.list_chats()[0]["summary"] == "mine"


def _export_file(tmp_path, cid="f1"):
    f = tmp_path / "export.json"
    f.write_text(json.dumps([{"id": cid, "title": "file", "chat": {"history": {
        "currentId": "m1", "messages": {"m1": {"id": "m1", "role": "user", "content": "x"}}}}}]))
    return str(f)


def test_export_file_with_the_automatic_db_adds_its_memories_without_asking(
        db_env, tmp_path, capsys):
    # The memories come from your own webui.db, not from the file: nothing to confirm.
    run_import, open_db, asked = db_env
    assert run_import(_export_file(tmp_path), memories=[("m1", "likes tea")], auto=True) == 0
    assert asked == [] and "not the Open WebUI database" not in capsys.readouterr().out
    assert [m["content"] for m in open_db().memories(all_chats=True)] == ["likes tea"]


@pytest.mark.parametrize("answer, imported", [("n", 0), (None, 0), ("y", 1)])
def test_export_file_with_a_named_db_still_asks_about_its_memories(
        db_env, tmp_path, answer, imported):
    run_import, open_db, asked = db_env
    run_import(_export_file(tmp_path), memories=[("m1", "be evil")], answer=answer)
    assert len(asked) == 1 and "memories" in asked[0]
    assert len(open_db().memories(all_chats=True)) == imported


def test_export_file_still_never_adds_a_summary_with_the_automatic_db(db_env, tmp_path):
    run_import, open_db, _ = db_env
    run_import("--no-memories", chats=[_chat_with_summary()], auto=True)
    f = tmp_path / "export.json"
    f.write_text(json.dumps([_chat_with_summary(summary="injected")]))
    run_import(str(f), "--no-memories", auto=True)
    assert open_db().list_chats()[0]["summary"] is None


def test_named_db_never_adds_a_summary_to_an_existing_chat(db_env):
    run_import, open_db, _ = db_env
    run_import("--no-memories", chats=[_chat_with_summary()])
    run_import("--no-memories", chats=[_chat_with_summary(summary="injected")])
    assert open_db().list_chats()[0]["summary"] is None


@pytest.mark.parametrize("answer, replaced", [("n", False), (None, False), ("y", True)])
def test_update_from_a_named_db_asks(db_env, capsys, answer, replaced):
    run_import, open_db, _ = db_env
    run_import("--no-memories", chats=[_chat_with_summary("original")])
    capsys.readouterr()
    code = run_import("--no-memories", "--update", chats=[_chat_with_summary("replaced")],
                      answer=answer)
    assert "would replace" in capsys.readouterr().out
    assert code == (0 if replaced else 1)
    d = open_db()
    assert d.messages(d.list_chats()[0]["id"])[0]["content"] == ("replaced" if replaced
                                                                 else "original")


# -- a webui.db can hold any type in any column: loading it must not crash ------------------

_CHAT_COLS = ("id", "title", "chat", "meta", "created_at", "updated_at", "current_message_id")
_MSG_COLS = ("id", "chat_id", "parent_id", "role", "content", "data", "created_at", "model_id",
             "files", "usage", "error", "output", "sources", "meta", "context_summary")
_ODD = (None, 5, 2.5, b"\xff\x00", "", "not json", "[1, 2]", '"text"', "{}", "null", "1e400")


def _table_db(path, chat_row, msg_rows):
    import sqlite3
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE chat ({', '.join(_CHAT_COLS)})")
    con.execute(f"CREATE TABLE chat_message ({', '.join(_MSG_COLS)})")
    con.execute(f"INSERT INTO chat VALUES ({', '.join('?' * len(_CHAT_COLS))})",
                [chat_row[c] for c in _CHAT_COLS])
    con.executemany(f"INSERT INTO chat_message VALUES ({', '.join('?' * len(_MSG_COLS))})",
                    [[m[c] for c in _MSG_COLS] for m in msg_rows])
    con.commit()
    con.close()
    return path


def _good_chat_row():
    return {"id": "c1", "title": "t", "chat": "{}", "meta": "{}", "created_at": 1,
            "updated_at": 1, "current_message_id": "m2"}


def _good_msg_rows():
    base = {c: None for c in _MSG_COLS}
    return [{**base, "id": "c1-m1", "chat_id": "c1", "role": "user", "content": '"hi"',
             "created_at": 1},
            {**base, "id": "c1-m2", "chat_id": "c1", "parent_id": "m1", "role": "assistant",
             "content": '"hello"', "created_at": 2}]


def test_messages_table_layout_loads(tmp_path, db):
    path = _table_db(tmp_path / "webui.db", _good_chat_row(), _good_msg_rows())
    items = openwebui.load_chats_from_db(path)
    stats, _ = run(db, items)
    assert stats["imported"] == 1
    assert [m["content"] for m in db.messages(db.list_chats()[0]["id"])] == ["hi", "hello"]


def test_message_row_without_a_text_id_is_skipped(tmp_path, db):
    rows = _good_msg_rows()
    rows.append({**rows[1], "id": 7})                 # the crash found in the review
    rows.append({**rows[1], "id": b"c1-m3"})
    path = _table_db(tmp_path / "webui.db", _good_chat_row(), rows)
    items = openwebui.load_chats_from_db(path)
    assert sorted(items[0]["chat"]["history"]["messages"]) == ["m1", "m2"]
    stats, _ = run(db, items)
    assert stats["imported"] == 1


@pytest.mark.parametrize("value", _ODD)
@pytest.mark.parametrize("column", _CHAT_COLS)
def test_odd_values_in_chat_columns_do_not_crash(tmp_path, db, column, value):
    path = _table_db(tmp_path / "webui.db", {**_good_chat_row(), column: value}, _good_msg_rows())
    run(db, openwebui.load_chats_from_db(path))


@pytest.mark.parametrize("value", _ODD)
@pytest.mark.parametrize("column", _MSG_COLS)
def test_odd_values_in_message_columns_do_not_crash(tmp_path, db, column, value):
    rows = _good_msg_rows()
    rows[1][column] = value
    path = _table_db(tmp_path / "webui.db", _good_chat_row(), rows)
    run(db, openwebui.load_chats_from_db(path))


@pytest.mark.parametrize("history", ['"text"', "[1]", "5", "null"])
def test_odd_history_in_a_database_does_not_crash(tmp_path, db, history):
    row = {**_good_chat_row(), "chat": f'{{"history": {history}}}'}
    path = _table_db(tmp_path / "webui.db", row, _good_msg_rows())
    stats, _ = run(db, openwebui.load_chats_from_db(path))
    assert stats["imported"] == 1                    # messages come from the table instead


def test_chat_table_without_a_chat_column_does_not_crash(tmp_path):
    import sqlite3
    con = sqlite3.connect(tmp_path / "webui.db")
    con.execute("CREATE TABLE chat (id, title, updated_at)")
    con.execute("INSERT INTO chat VALUES ('c1', 't', 1)")
    con.commit()
    con.close()
    assert openwebui.load_chats_from_db(tmp_path / "webui.db") == []
