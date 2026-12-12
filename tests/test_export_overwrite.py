"""Exports and backups never write through a symbolic link, and only replace a file that is
already there after asking. Default names are predictable (chat-3.jsonl), so in a folder
others can write to, a planted link would otherwise make amoeba overwrite any of your files;
and a typo or a pasted "/export jsonl ~/.bashrc" would silently destroy one."""

from __future__ import annotations

import json
import os
import sqlite3
import stat

import pytest

from amoeba import cli, exporters, private
from amoeba.db import DB
from amoeba.private import UnsafeTarget, open_private, write_private
from amoeba.repl import Repl

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


def mode(p):
    """Get a file's permission bits, without following a symbolic link.

    Args:
        p: The path.

    Returns:
        The permission bits, e.g. 0o600.
    """
    return stat.S_IMODE(os.stat(p, follow_symlinks=False).st_mode)


@pytest.fixture
def db(tmp_path):
    """Provide a database with one chat holding a message, an image and a memory.

    Its chat's id is in the db.chat attribute.

    Yields:
        The open database.
    """
    d = DB(tmp_path / "data" / "chat.db")
    chat = d.create_chat("t")
    mid = d.add_message(chat, "user", "hello")
    d.add_attachment(mid, "image", "p.png", "image/png", data=PNG)
    d.add_memory("likes tea")
    d.chat = chat
    yield d
    d.close()


@pytest.fixture
def victim(tmp_path):
    """Provide a file a planted link could point at, holding "precious".

    Returns:
        The file's path.
    """
    v = tmp_path / "victim.txt"
    v.write_text("precious")
    return v


def answers(monkeypatch, *replies):
    """Feed input(); no replies left means no terminal (EOF).

    Args:
        monkeypatch: The pytest monkeypatch fixture.
        *replies: The answers to give, in order.

    Returns:
        The list the questions asked are recorded in.
    """
    asked = []
    queue = list(replies)

    def fake(q):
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
    monkeypatch.setattr("builtins.input", fake)
    return asked


def leftovers(folder):
    """List temporary files an export or backup left behind in a folder.

    Args:
        folder: The folder.

    Returns:
        The names of .tmp and .backup- files.
    """
    return [p.name for p in folder.iterdir() if p.name.endswith(".tmp") or ".backup-" in p.name]


def test_writer_refuses_a_link_and_leaves_its_target_alone(tmp_path, victim):
    """Writing to a symbolic link is refused and its target is untouched."""
    link = tmp_path / "out.jsonl"
    link.symlink_to(victim)
    with pytest.raises(UnsafeTarget, match="symbolic link"):
        write_private(link, "evil")
    assert victim.read_text() == "precious" and link.is_symlink()
    assert leftovers(tmp_path) == []


def test_dangling_link_is_refused_too(tmp_path):
    """A link to a file that doesn't exist yet is refused too, and nothing is created."""
    link = tmp_path / "out.json"
    link.symlink_to(tmp_path / "would-be-created")
    with pytest.raises(UnsafeTarget):
        write_private(link, "x")
    assert not (tmp_path / "would-be-created").exists()


def test_link_planted_while_writing_is_replaced_not_followed(tmp_path, victim):
    """A link planted while writing is replaced by the file, not followed."""
    out = tmp_path / "out.jsonl"
    with open_private(out) as f:
        f.write("mine")
        out.symlink_to(victim)          # appears after the check, before the rename
    assert victim.read_text() == "precious"
    assert not out.is_symlink() and out.read_text() == "mine"


def test_failed_write_keeps_the_old_file(tmp_path):
    """A write that fails halfway leaves the old file and no temporary file."""
    out = tmp_path / "out.json"
    out.write_text("old export")
    with pytest.raises(RuntimeError):
        with open_private(out) as f:
            f.write("half")
            raise RuntimeError("disk full")
    assert out.read_text() == "old export" and leftovers(tmp_path) == []


def test_files_are_private_whatever_the_umask(tmp_path):
    """Written files are 0600 whatever the umask, even replacing a 0666 file."""
    old = os.umask(0)
    try:
        write_private(tmp_path / "a", "x")
        (tmp_path / "b").write_text("y")
        (tmp_path / "b").chmod(0o666)
        write_private(tmp_path / "b", "z")
    finally:
        os.umask(old)
    assert mode(tmp_path / "a") == mode(tmp_path / "b") == 0o600


def test_jsonl_export_refuses_a_link(db, tmp_path, victim):
    """A JSONL export to a link is refused."""
    link = tmp_path / "chat-1.jsonl"
    link.symlink_to(victim)
    with pytest.raises(UnsafeTarget):
        exporters.export_jsonl(db, [db.chat], link)
    assert victim.read_text() == "precious"


def test_memories_export_refuses_a_link(db, tmp_path, victim):
    """A memories export to a link is refused."""
    (tmp_path / "m.json").symlink_to(victim)
    with pytest.raises(UnsafeTarget):
        exporters.export_memories(db, tmp_path / "m.json")
    assert victim.read_text() == "precious"


def test_markdown_folder_that_is_a_link_is_refused(db, tmp_path):
    """A Markdown export into a folder that is a link is refused."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "md").symlink_to(elsewhere)
    with pytest.raises(UnsafeTarget):
        exporters.export_markdown(db, [db.chat], tmp_path / "md")
    with pytest.raises(UnsafeTarget):
        exporters.output_paths(db, "markdown", [db.chat], tmp_path / "md")
    assert list(elsewhere.iterdir()) == []


def test_markdown_files_folder_that_is_a_link_is_refused(db, tmp_path):
    """A Markdown export whose image folder is a link is refused."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    md = tmp_path / "md"
    md.mkdir()
    (md / f"{db.chat:04d}-t_files").symlink_to(elsewhere)
    with pytest.raises(UnsafeTarget):
        exporters.export_markdown(db, [db.chat], md)
    assert list(elsewhere.iterdir()) == []


def test_markdown_file_that_is_a_link_is_refused(db, tmp_path, victim):
    """A Markdown export whose .md file is a link is refused."""
    md = tmp_path / "md"
    md.mkdir()
    (md / f"{db.chat:04d}-t.md").symlink_to(victim)
    with pytest.raises(UnsafeTarget):
        exporters.export_markdown(db, [db.chat], md)
    assert victim.read_text() == "precious"


def test_markdown_export_still_writes_images_and_text(db, tmp_path):
    """A Markdown export writes private folders, the images and the text."""
    exporters.export_markdown(db, [db.chat], tmp_path / "a" / "md")
    md = tmp_path / "a" / "md"
    files = md / f"{db.chat:04d}-t_files"
    assert mode(md) == mode(files) == 0o700
    assert [p.read_bytes() for p in files.iterdir()] == [PNG]
    text = (md / f"{db.chat:04d}-t.md").read_text()
    assert "hello" in text and f"{db.chat:04d}-t_files/" in text
    assert leftovers(md) == [] and leftovers(files) == []


def test_markdown_into_an_existing_real_folder(db, tmp_path, monkeypatch):
    """A Markdown export into the current folder works."""
    monkeypatch.chdir(tmp_path)
    exporters.export_markdown(db, [db.chat], tmp_path / ".")
    assert (tmp_path / f"{db.chat:04d}-t.md").exists()


def test_output_paths_list_what_markdown_would_replace(db, tmp_path):
    """output_paths lists each chat's .md file and image folder, or the one file."""
    md = tmp_path / "md"
    assert exporters.output_paths(db, "markdown", [db.chat], md) == [
        md / f"{db.chat:04d}-t.md", md / f"{db.chat:04d}-t_files"]
    assert exporters.output_paths(db, "jsonl", [db.chat], tmp_path / "x") == [tmp_path / "x"]


def test_backup_refuses_a_link(db, tmp_path, victim):
    """A backup to a link is refused and leaves no temporary file."""
    (tmp_path / "b.db").symlink_to(victim)
    with pytest.raises(UnsafeTarget):
        db.backup(tmp_path / "b.db")
    assert victim.read_text() == "precious"
    assert leftovers(tmp_path / "data") == []


def test_backup_is_a_working_private_copy(db, tmp_path):
    """A backup is a private, working copy of the database."""
    db.backup(tmp_path / "b.db")
    assert mode(tmp_path / "b.db") == 0o600
    con = sqlite3.connect(tmp_path / "b.db")
    assert con.execute("SELECT content FROM messages").fetchall() == [("hello",)]
    con.close()
    assert leftovers(tmp_path / "data") == [] and leftovers(tmp_path) == []


def test_backup_never_opens_the_destination_by_name_for_sqlite(db, tmp_path, monkeypatch):
    """SQLite only ever opens files in amoeba's own folder while backing up."""
    real = sqlite3.connect
    opened = []
    monkeypatch.setattr(sqlite3, "connect", lambda p, *a, **k: opened.append(str(p)) or real(p, *a, **k))
    db.backup(tmp_path / "b.db")
    assert opened and all(os.path.dirname(p) == str(tmp_path / "data") for p in opened)


def test_backup_to_another_filesystem(db, tmp_path):
    """A backup to another filesystem works."""
    shm = "/dev/shm"
    if not os.path.isdir(shm) or os.stat(shm).st_dev == os.stat(tmp_path).st_dev:
        pytest.skip("no second filesystem")
    out = os.path.join(shm, f"amoeba-test-{os.getpid()}.db")
    try:
        db.backup(out)
        assert mode(out) == 0o600 and os.path.getsize(out) > 0
    finally:
        os.unlink(out)


def test_failed_backup_keeps_the_old_file(db, tmp_path, monkeypatch):
    """A backup that fails halfway leaves the old file and no temporary files."""
    (tmp_path / "b.db").write_text("old backup")
    monkeypatch.setattr("shutil.copyfileobj", lambda *a: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        db.backup(tmp_path / "b.db")
    assert (tmp_path / "b.db").read_text() == "old backup"
    assert leftovers(tmp_path) == [] and leftovers(tmp_path / "data") == []


@pytest.fixture
def run(tmp_path, monkeypatch, db):
    """Provide a function that runs amoeba's command line with a private test config, in a
    work folder.

    Returns:
        A function taking the command-line arguments and returning the exit status.
    """
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    cfg.chmod(0o600)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return lambda *args: cli.main(["--config", str(cfg), *args])


CLI_CASES = [["export", "chats", "--format", "jsonl"], ["export", "chats"],
             ["export", "memories"], ["backup"]]


@pytest.mark.parametrize("args", CLI_CASES)
@pytest.mark.parametrize("reply", ["n", "", None])          # no, Enter, no terminal
def test_cli_asks_before_replacing_and_no_keeps_the_file(run, monkeypatch, capsys, args, reply):
    """The command line asks before replacing a file; no, Enter and no terminal keep it."""
    target = os.path.abspath("out")
    with open(target, "w") as f:
        f.write("keep me")
    asked = answers(monkeypatch, *([reply] if reply is not None else []))
    assert run(*args, "-o", target) == 1
    assert len(asked) == 1 and "already exists" in asked[0]
    assert open(target).read() == "keep me"
    assert "--force" in capsys.readouterr().err


@pytest.mark.parametrize("args", CLI_CASES)
def test_cli_replaces_after_yes(run, monkeypatch, args):
    """The command line replaces the file after a yes."""
    with open("out", "w") as f:
        f.write("old")
    answers(monkeypatch, "y")
    assert run(*args, "-o", "out") == 0
    assert open("out", "rb").read() != b"old"


@pytest.mark.parametrize("args", CLI_CASES)
def test_cli_force_replaces_without_asking(run, monkeypatch, args):
    """--force replaces the file without asking."""
    with open("out", "w") as f:
        f.write("old")
    asked = answers(monkeypatch)
    assert run(*args, "-o", "out", "--force") == 0
    assert asked == [] and open("out", "rb").read() != b"old"


@pytest.mark.parametrize("args", CLI_CASES)
@pytest.mark.parametrize("force", [[], ["--force"]])
def test_cli_refuses_a_link_even_with_force(run, monkeypatch, capsys, victim, args, force):
    """The command line refuses a link, even with --force, without asking."""
    os.symlink(victim, "out")
    asked = answers(monkeypatch, "y")
    assert run(*args, "-o", "out", *force) == 1
    assert asked == [] and victim.read_text() == "precious"
    assert "symbolic link" in capsys.readouterr().err


@pytest.mark.parametrize("args", CLI_CASES)
def test_cli_new_file_asks_nothing(run, monkeypatch, args):
    """Writing a new file asks nothing."""
    asked = answers(monkeypatch)
    assert run(*args, "-o", "new") == 0
    assert asked == [] and os.path.exists("new")


def test_cli_markdown_asks_once_for_files_already_in_the_folder(run, db, monkeypatch, capsys):
    """A Markdown export asks once about all the files already in the folder."""
    asked = answers(monkeypatch)
    assert run("export", "chats", "--format", "markdown", "-o", "md") == 0
    assert asked == []
    assert run("export", "chats", "--format", "markdown", "-o", "md") == 1
    assert len(asked) == 1 and "Replace them?" in asked[0]
    out = capsys.readouterr().out
    assert "2 of the files already exist" in out and "-t_files" in out
    answers(monkeypatch, "y")
    assert run("export", "chats", "--format", "markdown", "-o", "md") == 0


def test_cli_markdown_into_a_folder_with_other_files_asks_nothing(run, monkeypatch):
    """A Markdown export asks nothing when the folder only has unrelated files."""
    os.mkdir("md")
    with open("md/notes.txt", "w") as f:
        f.write("mine")
    asked = answers(monkeypatch)
    assert run("export", "chats", "--format", "markdown", "-o", "md") == 0
    assert asked == [] and open("md/notes.txt").read() == "mine"


def repl(db):
    """Create a Repl for the test chat without starting a session.

    Args:
        db: The database, with the chat's id in db.chat.

    Returns:
        The Repl.
    """
    r = Repl.__new__(Repl)
    r.db, r.chat_id = db, db.chat
    return r


def test_slash_export_asks_and_no_keeps_the_file(db, tmp_path, monkeypatch, capsys):
    """/export asks before replacing a file; Enter keeps it and yes replaces it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / f"chat-{db.chat}.jsonl").write_text("keep me")
    asked = answers(monkeypatch, "")
    repl(db).cmd_export("jsonl")
    assert len(asked) == 1 and (tmp_path / f"chat-{db.chat}.jsonl").read_text() == "keep me"
    assert "nothing exported" in capsys.readouterr().out
    answers(monkeypatch, "y")
    repl(db).cmd_export("jsonl")
    assert json.loads((tmp_path / f"chat-{db.chat}.jsonl").read_text())["title"] == "t"


def test_pasted_export_over_a_dotfile_does_not_destroy_it(db, tmp_path, monkeypatch):
    """A pasted /export over a dotfile doesn't destroy it without an answer."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text("export PATH=...")
    monkeypatch.setenv("HOME", str(home))
    answers(monkeypatch)                                    # no answer
    repl(db).cmd_export("jsonl ~/.bashrc")
    assert (home / ".bashrc").read_text() == "export PATH=..."


def test_slash_export_through_a_link_is_refused(db, tmp_path, monkeypatch, victim):
    """/export through a link is refused."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / f"chat-{db.chat}.jsonl").symlink_to(victim)
    answers(monkeypatch, "y")
    with pytest.raises(UnsafeTarget):
        repl(db).cmd_export("jsonl")                       # the REPL shows it as "! /export failed"
    assert victim.read_text() == "precious"


def test_existing_helper(tmp_path):
    """existing lists the paths that are already there, folders included."""
    (tmp_path / "a").write_text("x")
    (tmp_path / "d").mkdir()
    assert private.existing([tmp_path / "a", tmp_path / "b", tmp_path / "d"]) == [
        tmp_path / "a", tmp_path / "d"]
