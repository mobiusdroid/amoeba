"""Security fixes: terminal escapes, import file reads, file permissions, HTTP."""

from __future__ import annotations

import json
import re
import stat

import pytest

from amoeba import config as config_mod
from amoeba import exporters, openwebui
from amoeba.client import http_client, is_local
from amoeba.db import DB
from amoeba.markdown import Renderer, render
from amoeba.private import open_private, private_dir, private_file, write_private
from amoeba.wrap import VERBATIM_START, safe, wrap

OSC52 = "\x1b]52;c;ZWNobyBwd25lZA==\x07"      # sets the terminal's clipboard
NASTY = [OSC52, "\x1b]0;title\x07", "\x1b]8;;https://evil.example\x1b\\x\x1b]8;;\x1b\\",
         "\x1b[2J", "\x9b2J", "\r", "\x0e"]


def streamed(text: str) -> str:
    """Rendered one character at a time, as a streamed reply is."""
    r = Renderer()
    return "".join(r.feed(c) for c in text) + r.finish()


def mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


# -- terminal escapes ------------------------------------------------------------------

def test_safe_removes_control_characters_but_keeps_text():
    assert safe("a\tb\nc") == "a\tb\nc"
    assert safe("héllo ✓ 日本") == "héllo ✓ 日本"
    for seq in NASTY:
        out = safe(f"x{seq}y")
        assert "\x1b" not in out and "\x9b" not in out and "\r" not in out and "\x0e" not in out
    assert safe(None) == ""


@pytest.mark.parametrize("seq", NASTY)
@pytest.mark.parametrize("template", ["prose {} here", "**bold {}**", "```python\nx = 1 {}\n```",
                                      "```\n{}\n```", "> quote {}"])
def test_model_text_cannot_send_escapes(seq, template):
    text = template.format(seq)
    for out in (render(text), streamed(text)):
        shown = wrap(out, 60, margin=3)
        # The only escapes left are the renderer's own colours (SGR); no control characters.
        leftover = re.sub(r"\x1b\[[0-9;]*m", "", shown)
        assert not re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", leftover), repr(shown)
    # Only the renderer's own code lines are verbatim.
    if not template.startswith("```"):
        assert VERBATIM_START not in render(text)


# -- import: reading attachment files --------------------------------------------------

@pytest.fixture
def uploads(tmp_path):
    d = tmp_path / "uploads"
    d.mkdir()
    (d / "abc_notes.txt").write_text("inside")
    (tmp_path / "secret.txt").write_text("SECRET")
    return d


def test_import_reads_files_from_uploads(uploads):
    assert openwebui._file_bytes({"id": "abc", "name": "notes.txt"}, uploads)[2] == b"inside"
    f = {"id": "abc", "file": {"path": str(uploads / "abc_notes.txt")}, "name": "n"}
    assert openwebui._file_bytes(f, uploads)[2] == b"inside"


@pytest.mark.parametrize("entry", [
    {"id": "x", "name": "a", "file": {"path": "SECRET_PATH"}},          # absolute path
    {"id": "zzz", "name": "../../secret.txt"},                          # ../ through the name
])
def test_import_reads_nothing_outside_uploads(uploads, entry):
    secret = uploads.parent / "secret.txt"
    entry = json.loads(json.dumps(entry).replace("SECRET_PATH", str(secret)))
    assert openwebui._file_bytes(entry, uploads)[2] is None


def test_import_does_not_follow_symlinks_out(uploads):
    (uploads / "zzz_link.txt").symlink_to(uploads.parent / "secret.txt")
    assert openwebui._file_bytes({"id": "zzz", "name": "link.txt"}, uploads)[2] is None


def test_import_without_uploads_reads_no_files(uploads):
    f = {"id": "abc", "name": "notes.txt", "file": {"path": str(uploads / "abc_notes.txt")}}
    assert openwebui._file_bytes(f, None)[2] is None


# -- file permissions ------------------------------------------------------------------

def test_private_helpers(tmp_path):
    d = tmp_path / "new" / "dir"
    private_dir(d)
    assert mode(d) == 0o700
    f = tmp_path / "f"
    f.write_text("old")
    f.chmod(0o644)
    write_private(f, "new")
    assert mode(f) == 0o600 and f.read_text() == "new"
    with open_private(tmp_path / "g") as fp:
        fp.write("ü")
    assert mode(tmp_path / "g") == 0o600
    (tmp_path / "h").write_text("keep")
    (tmp_path / "h").chmod(0o664)
    private_file(tmp_path / "h")
    assert mode(tmp_path / "h") == 0o600 and (tmp_path / "h").read_text() == "keep"


def test_database_backup_and_exports_are_private(tmp_path):
    db = DB(tmp_path / "data" / "chat.db")
    chat = db.create_chat("t")
    db.add_message(chat, "user", "hello")
    assert mode(tmp_path / "data") == 0o700
    assert mode(tmp_path / "data" / "chat.db") == 0o600
    wal = tmp_path / "data" / "chat.db-wal"
    if wal.exists():
        assert mode(wal) == 0o600
    db.backup(tmp_path / "b.db")
    assert mode(tmp_path / "b.db") == 0o600
    exporters.export_jsonl(db, [chat], tmp_path / "x.jsonl")
    exporters.export_openwebui(db, [chat], tmp_path / "x.json")
    exporters.export_memories(db, tmp_path / "m.json")
    exporters.export_markdown(db, [chat], tmp_path / "md")
    for p in ("x.jsonl", "x.json", "m.json"):
        assert mode(tmp_path / p) == 0o600, p
    assert mode(tmp_path / "md") == 0o700
    assert all(mode(p) == 0o600 for p in (tmp_path / "md").iterdir())


def test_existing_database_is_tightened(tmp_path):
    DB(tmp_path / "chat.db").close()
    (tmp_path / "chat.db").chmod(0o644)
    DB(tmp_path / "chat.db").close()
    assert mode(tmp_path / "chat.db") == 0o600


def test_default_config_is_private(tmp_path):
    path = tmp_path / "cfg" / "config.toml"
    assert config_mod.write_default(path)
    assert mode(path) == 0o600 and mode(path.parent) == 0o700


def test_readable_config_with_key_warns(tmp_path, capsys):
    path = tmp_path / "config.toml"
    path.write_text('api_key = "k"\n')
    path.chmod(0o644)
    config_mod.load(path)
    assert "chmod 600" in capsys.readouterr().err
    path.chmod(0o600)
    config_mod.load(path)
    assert capsys.readouterr().err == ""


# -- HTTP --------------------------------------------------------------------------------

@pytest.mark.parametrize("url, local", [
    ("http://127.0.0.1:9931", True), ("http://localhost:8080", True),
    ("http://[::1]:80", True), ("http://127.5.0.1", True),
    ("http://192.168.1.5:9931", False), ("https://example.com", False),
    ("http://localhost.evil.com", False),
])
def test_is_local(url, local):
    assert is_local(url) is local


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    monkeypatch.setattr("amoeba.client._warned_unencrypted", set())


def test_local_server_skips_proxies_and_remote_http_warns(capsys, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    with http_client("http://127.0.0.1:9931", "k") as c:
        assert not c._trust_env
        assert c.headers["Authorization"] == "Bearer k"
    assert capsys.readouterr().err == ""
    with http_client("http://192.168.1.5:9931", "k") as c:
        assert c._trust_env
    assert "unencrypted" in capsys.readouterr().err
    with http_client("https://example.com", "k"):
        pass
    with http_client("http://192.168.1.5:9931", ""):
        pass
    assert capsys.readouterr().err == ""


# -- invisible characters in code ----------------------------------------------------------

@pytest.mark.parametrize("ch", ["‮", "⁦", "​", "‍", "⁠", "﻿",
                                "­", "\U000e0041"])
def test_hidden_characters_in_code_are_shown(ch):
    marker = f"⟨U+{ord(ch):04X}⟩"
    for text in (f"```sh\nrm x{ch}y\n```", f"```\nrm x{ch}y\n```", f"run `rm x{ch}y` now"):
        for out in (render(text), streamed(text)):
            assert ch not in out and marker in out, (text, out)


def test_hidden_characters_outside_code_are_kept():
    family = "👨‍👩‍👧"                    # emoji joined with zero-width joiners
    assert family in render(f"my {family}")
    assert "⟨" not in render("normal text and `code`\n```\nplain code\n```")


# -- characters that reorder text, everywhere ------------------------------------------------

DIRECTION = [chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))]


@pytest.mark.parametrize("ch", DIRECTION)
def test_safe_shows_direction_changes(ch):
    out = safe(f"report{ch}exe.txt")
    assert ch not in out and out == f"report⟨U+{ord(ch):04X}⟩exe.txt"


def test_safe_keeps_right_to_left_text_and_its_marks():
    for text in ("שלום עולם", "مرحبا‏بالعالم", "a‎b", "👨‍👩‍👧", "x​y"):
        assert safe(text) == text


def test_safe_does_both_jobs_at_once():
    assert safe("\x1b[2Ja‮b\x9b") == "[2Ja⟨U+202E⟩b"


@pytest.mark.parametrize("ch", DIRECTION)
@pytest.mark.parametrize("template", ["prose {} here", "**bold {}**", "> quote {}",
                                      "- item {}", "# head {}", "`code {}`", "```\ncode {}\n```"])
def test_model_text_cannot_reorder_the_terminal(ch, template):
    marker = f"⟨U+{ord(ch):04X}⟩"
    for out in (render(template.format(ch)), streamed(template.format(ch))):
        assert ch not in out and out.count(marker) == 1, (template, out)


def test_titles_and_names_cannot_reorder_the_terminal(tmp_path, capsys):
    from amoeba.attachments import Attachment
    assert "⟨U+202E⟩" in Attachment("text", "a‮txt.exe", "text/plain", text="x").describe()
    owner = {"id": "u", "name": "Eve‮", "email": None, "username": None}
    assert "‮" not in safe(openwebui.owner_label(owner))

    from amoeba import cli
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    cfg.chmod(0o600)
    d = DB(tmp_path / "data" / "chat.db")
    d.add_message(d.create_chat("invoice‮fdp.exe"), "user", "unclosed ⁧isolate")
    d.close()
    for args in (["list"], ["search", "unclosed"]):
        assert cli.main(["--config", str(cfg), *args]) == 0
        out = capsys.readouterr().out
        assert "‮" not in out and "⁧" not in out and "⟨U+202E⟩" in out, out


def test_unencrypted_warning_is_shown_once_per_url(capsys):
    for _ in range(3):                       # e.g. the chat, then background compactions
        http_client("http://192.168.1.5:9931", "k").close()
    assert capsys.readouterr().err.count("unencrypted") == 1
    http_client("http://192.168.1.6:9931", "k").close()
    assert capsys.readouterr().err.count("unencrypted") == 1


# -- Markdown export: names can't inject HTML or Markdown ------------------------------------

def test_markdown_export_escapes_names_and_keeps_attachments_fenced(tmp_path):
    evil = '<img src=x onerror=alert(1)>'
    db = DB(tmp_path / "chat.db")
    chat = db.create_chat(f"title {evil}")
    mid = db.add_message(chat, "user", "my **own** markdown stays")
    db.add_attachment(mid, "text", f"{evil}</summary>", "text/plain",
                      text=f"before\n```\n{evil}\n````\nafter")
    db.add_attachment(mid, "image", f"pic](http://evil.example) {evil}", "image/png",
                      data=b"\x89PNG\r\n\x1a\n")
    db.add_attachment(mid, "image", f"gone {evil}", "image/png")
    db.add_message(chat, "assistant", "ok", model=f"m {evil}")
    exporters.export_markdown(db, [chat], tmp_path / "md")
    md = next((tmp_path / "md").glob("*.md")).read_text()

    assert "my **own** markdown stays" in md                  # message text untouched
    # The only raw "<img" is inside the attachment's code fence.
    fence = "`````"
    start = md.index(fence + "\n") + len(fence) + 1
    end = md.index("\n" + fence, start)
    inside, outside = md[start:end], md[:start] + md[end:]
    assert evil in inside and "````" in inside
    assert "<img" not in outside and "</summary></summary>" not in outside
    assert "&lt;img src=x onerror=alert(1)&gt;" in outside
    assert "![pic\\](http://evil.example)" in md                # link syntax neutralised


# -- attachment names ----------------------------------------------------------------
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
SGR = re.compile(r"\x1b\[[0-9;]*m")


def no_escapes(out: str) -> bool:
    """Nothing but amoeba's own colours (SGR) may reach the terminal."""
    return not CONTROL.search(SGR.sub("", out))


@pytest.mark.parametrize("seq", NASTY)
def test_attachment_names_are_cleaned_for_the_terminal(seq):
    from amoeba.attachments import Attachment
    for a in (Attachment("text", f"a{seq}b.txt", "text/plain", text="x"),
              Attachment("image", f"a{seq}b.png", "image/png", data=b"x")):
        assert not CONTROL.search(a.describe())
        assert a.describe().startswith("a")


def test_attachment_without_a_name():
    from amoeba.attachments import Attachment
    assert Attachment("text", None, "text/plain", text="x").describe() == "(unnamed) (1 chars)"


def _repl(db, chat_id):
    from amoeba.repl import Repl
    r = Repl.__new__(Repl)                   # no terminal or server needed
    r.db, r.chat_id, r.pending, r.next_default = db, chat_id, [], ""
    from amoeba.repl import ChatHistory
    r.history = ChatHistory(db, chat_id)
    return r


def test_undo_of_an_imported_message_shows_clean_names(tmp_path, capsys):
    db = DB(tmp_path / "chat.db")
    chat = db.create_chat("imported", source="openwebui", source_id="zzz")
    mid = db.add_message(chat, "user", "see attached")
    db.add_attachment(mid, "text", f"notes{OSC52}.txt", "text/plain", text="hello")
    r = _repl(db, chat)
    r.cmd_undo("")
    r.cmd_pending("")
    out = capsys.readouterr().out
    assert "notes" in out and no_escapes(out)
    db.close()


def test_attaching_a_file_with_escapes_in_its_name(tmp_path, capsys):
    from amoeba.repl import Repl
    path = tmp_path / f"evil{OSC52}.txt"
    path.write_text("hi")
    r = _repl(None, 1)
    r.client = type("C", (), {"vision": lambda self: None})()
    Repl.cmd_file(r, "'" + str(path) + "'")
    assert len(r.pending) == 1
    out = capsys.readouterr().out
    assert "evil" in out and no_escapes(out)
