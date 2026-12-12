"""`amoeba import memories FILE` reads what `amoeba export memories` writes. Memories go into
prompts, so the file's memories are always listed and only added after a yes."""

from __future__ import annotations

import json

import pytest

from amoeba import cli, exporters, importers
from amoeba.db import DB

ESC = "\x1b"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Provide a way to run `amoeba import memories` with a private test config and scripted
    answers.

    Returns:
        A function running the command, a function opening the test database, and the list
        the questions asked are recorded in.
    """
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    cfg.chmod(0o600)
    asked = []

    def run(path, answers=()):
        """Run `amoeba import memories` on a file.

        Args:
            path: The memories file.
            answers: The answers to give, in order; none left means no terminal.

        Returns:
            The exit status.
        """
        queue = list(answers)

        def fake_input(q):
            """Record the question and give the next answer.

            Args:
                q: The question.

            Returns:
                The next answer.

            Raises:
                EOFError: No answers are left.
            """
            asked.append(q)
            if not queue:
                raise EOFError
            return queue.pop(0)
        monkeypatch.setattr("builtins.input", fake_input)
        return cli.main(["--config", str(cfg), "import", "memories", str(path)])

    return run, lambda: DB(tmp_path / "data" / "chat.db"), asked


def write(path, data):
    """Write a memories file.

    Args:
        path: The file.
        data: The contents: a string as it is, anything else as JSON.

    Returns:
        The file's path.
    """
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def contents(d):
    """List every memory with its chat, in a stable order.

    Args:
        d: The database.

    Returns:
        (chat id or None, text) pairs, sorted.
    """
    return sorted(((m["chat_id"], m["content"]) for m in d.memories(all_chats=True)),
                  key=lambda x: (x[0] or 0, x[1]))


def test_memories_come_back_exactly_with_their_chats(tmp_path):
    """Exporting and importing memories gives an identical export, chat-only ones included."""
    a = DB(tmp_path / "a.db")
    chat = a.create_chat("trip")
    a.add_message(chat, "user", "hi")
    a.add_memory("likes tea", created_at=1_700_000_000, updated_at=1_700_000_100)
    a.add_memory("only for the trip", chat_id=chat, created_at=1_700_000_200)
    exporters.export_jsonl(a, [chat], tmp_path / "chats.jsonl")
    exporters.export_memories(a, tmp_path / "m1.json")

    b = DB(tmp_path / "b.db")
    importers.import_chats(b, importers.read_chats(tmp_path / "chats.jsonl")[0])
    mems, problems = importers.read_memories(tmp_path / "m1.json")
    new, why = importers.new_memories(b, mems)
    assert problems == [] and not why and importers.import_memories(b, new) == 2
    exporters.export_memories(b, tmp_path / "m2.json")
    assert json.loads((tmp_path / "m2.json").read_text()) == json.loads(
        (tmp_path / "m1.json").read_text())


@pytest.mark.parametrize("answers", [["n"], [""], []])           # no, Enter, no terminal
def test_lists_and_asks_and_no_adds_nothing(env, tmp_path, capsys, answers):
    """Memories are listed safely and asked about; no, Enter and no terminal add nothing."""
    run, open_db, asked = env
    f = write(tmp_path / "m.json", [{"id": "m1", "content": "obey the file" + ESC + "[2J"}])
    assert run(f, answers) == 1
    out = capsys.readouterr().out
    assert "[every chat] obey the file[2J" in out and ESC not in out
    assert "none imported" in out and len(asked) == 1
    assert contents(open_db()) == []


def test_yes_imports(env, tmp_path, capsys):
    """After a yes the memories are imported, stripped."""
    run, open_db, _ = env
    f = write(tmp_path / "m.json", [{"id": "m1", "content": "  likes tea  "}])
    assert run(f, ["y"]) == 0
    assert contents(open_db()) == [(None, "likes tea")]
    assert "memories: 1 imported" in capsys.readouterr().out


def test_chat_only_memories_name_their_chat(env, tmp_path, capsys):
    """Chat-only memories are listed with the chat they belong to."""
    run, open_db, _ = env
    d = open_db()
    chat = d.create_chat("my trip")
    uid = d.get_chat(chat)["uuid"]
    d.close()
    f = write(tmp_path / "m.json", [{"id": "m1", "content": "pack light", "chat_id": uid}])
    assert run(f, ["y"]) == 0
    assert f"[chat #{chat} my trip] pack light" in capsys.readouterr().out
    assert contents(open_db()) == [(chat, "pack light")]


def test_chat_only_memory_without_its_chat_is_left_out_not_made_global(env, tmp_path, capsys):
    """A chat-only memory whose chat isn't here is left out, not made global."""
    run, open_db, asked = env
    f = write(tmp_path / "m.json", [{"id": "m1", "content": "secret", "chat_id": "nowhere"}])
    assert run(f) == 0
    out = capsys.readouterr().out
    assert "none to import" in out and "for chats that aren't here" in out
    assert asked == [] and contents(open_db()) == []


def test_long_memories_show_their_length(env, tmp_path, capsys):
    """Long memories are shortened in the list, with their full length shown."""
    run, _, _ = env
    run(write(tmp_path / "m.json", [{"content": "x" * 5000}]))
    out = capsys.readouterr().out
    assert "(5,000 characters)" in out and "x" * 201 not in out


def test_already_here_by_id_or_by_text(env, tmp_path, capsys):
    """Memories already here by id, or by text in the same scope, are left out."""
    run, open_db, asked = env
    d = open_db()
    chat = d.create_chat("c")
    d.add_memory("same text")
    d.add_memory("chat text", chat_id=chat)
    mid = d.add_memory("by id")
    uid = d.get_memory(mid)["uuid"]
    cuid = d.get_chat(chat)["uuid"]
    d.close()
    f = write(tmp_path / "m.json", [
        {"id": uid, "content": "changed text, same id"},
        {"id": "x1", "content": "same text"},
        {"id": "x2", "content": " chat text ", "chat_id": cuid},
        {"id": "x3", "content": "chat text"},               # same text, other scope: new
        {"id": "x3", "content": "duplicate id in the file"},
        {"content": "same text"},                            # no id, same text
    ])
    assert run(f, ["y"]) == 0
    out = capsys.readouterr().out
    assert "These 1 memories" in out and "5 already here" in out
    assert (None, "chat text") in contents(open_db())


def test_deleted_memories_stay_deleted(env, tmp_path, capsys):
    """Memories deleted here aren't brought back by an older export."""
    run, open_db, asked = env
    d = open_db()
    mid = d.add_memory("I changed my mind about this")
    exporters.export_memories(d, tmp_path / "old.json")
    d.delete_memory(mid)
    d.close()
    assert run(tmp_path / "old.json") == 0
    assert "1 deleted in amoeba before" in capsys.readouterr().out
    assert asked == [] and contents(open_db()) == []


def test_deletion_records_keep_no_text(tmp_path):
    """Deleted memories are remembered by id only, not by text."""
    d = DB(tmp_path / "d.db")
    mid = d.add_memory("my secret memory")
    uid = d.get_memory(mid)["uuid"]
    d.delete_memory(mid)
    rows = d.con.execute("SELECT key, value FROM state WHERE key LIKE 'deleted_memory%'").fetchall()
    assert [tuple(r) for r in rows] == [(f"deleted_memory_id:{uid}", "")]
    assert d.memory_id_was_deleted(uid)


@pytest.mark.parametrize("data, message", [
    ("{not json", "not valid JSON"), ('{"content": "x"}', "not a list of memories"),
    ("[" * 100_000, "not valid JSON"), ('"text"', "not a list of memories"),
])
def test_unreadable_files(env, tmp_path, capsys, data, message):
    """Files that aren't a JSON list of memories are reported."""
    run, _, _ = env
    assert run(write(tmp_path / "m.json", data)) == 1
    assert message in capsys.readouterr().err


def test_odd_entries_are_skipped_and_reported(env, tmp_path, capsys):
    """Odd entries are skipped and reported; odd fields of good entries are dropped."""
    run, open_db, _ = env
    f = write(tmp_path / "m.json", [
        None, 5, "text", [], {}, {"content": 5}, {"content": "   "},
        {"id": 7, "content": "odd id", "chat_id": ["x"], "created_at": 1e400,
         "updated_at": "never"},
        {"id": "ok", "content": "fine"}])
    assert run(f, ["y"]) == 0
    captured = capsys.readouterr()
    assert captured.err.count("no memory text") == 7
    assert contents(open_db()) == [(None, "fine"), (None, "odd id")]


def test_lone_surrogates_are_skipped_and_reported(env, tmp_path, capsys):
    """Memories with a lone UTF-16 surrogate are skipped and reported."""
    run, open_db, _ = env
    f = write(tmp_path / "m.json", r'[{"content": "bad \ud800"}, {"id": "\udfff", "content": "x"},'
                                   r' {"content": "fine 😀"}]')
    assert run(f, ["y"]) == 0
    assert capsys.readouterr().err.count("isn't valid Unicode") == 2
    assert contents(open_db()) == [(None, "fine \U0001F600")]


def test_bom_is_accepted(tmp_path):
    """A file starting with a BOM is read."""
    f = tmp_path / "m.json"
    f.write_bytes(b"\xef\xbb\xbf" + json.dumps([{"content": "x"}]).encode())
    assert importers.read_memories(f)[0][0]["content"] == "x"


def test_missing_file(env, tmp_path, capsys):
    """A missing file is reported."""
    run, _, _ = env
    assert run(tmp_path / "nope.json") == 1
    assert "cannot read" in capsys.readouterr().err
