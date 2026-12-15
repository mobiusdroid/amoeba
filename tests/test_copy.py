"""/copy puts the last reply on the clipboard as the model wrote it."""

from __future__ import annotations

import subprocess

import pytest

from test_unsaved_chat import repl

from amoeba import clipboard
from amoeba import repl as repl_module
from amoeba.clipboard import ClipboardError


@pytest.fixture
def copied(monkeypatch):
    """Replace the clipboard with a list.

    Returns:
        The texts copied so far.
    """
    texts = []
    monkeypatch.setattr(repl_module, "copy_text", texts.append)
    return texts


@pytest.fixture
def tools(monkeypatch):
    """Pretend wl-copy and xclip are installed, on Wayland, and record how they are run.

    Returns:
        A dict with "calls" (each command and its run() options) and "codes" (each tool's
        exit code, or an exception to raise; 0 if not set).
    """
    state = {"calls": [], "codes": {}}

    def run(cmd, **options):
        """Stand in for subprocess.run.

        Args:
            cmd: The command.
            **options: The options of subprocess.run.

        Returns:
            The finished process.

        Raises:
            Exception: The tool's entry in "codes", if it is an exception.
        """
        state["calls"].append((cmd, options))
        code = state["codes"].get(cmd[0], 0)
        if isinstance(code, Exception):
            raise code
        return subprocess.CompletedProcess(cmd, code)

    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(clipboard.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(clipboard.subprocess, "run", run)
    return state


def test_copies_the_last_reply_as_written(cfg, db, copied, capsys):
    """The Markdown, long lines and code indentation are copied without margin or wrapping."""
    reply = "**Bold** " + "word " * 60 + "\n\n```python\nif x:\n\ty = 1\n    z = 2\n```"
    chat = db.create_chat("t")
    db.add_message(chat, "user", "q1")
    db.add_message(chat, "assistant", "older")
    db.add_message(chat, "user", "q2")
    db.add_message(chat, "assistant", reply)
    repl(cfg, db, chat_id=chat).dispatch("/copy")
    assert copied == [reply]
    assert "copied the last reply" in capsys.readouterr().out


def test_skips_messages_that_are_not_replies(cfg, db, copied):
    """After a failed or empty reply, the last one with text is copied."""
    chat = db.create_chat("t")
    db.add_message(chat, "user", "q1")
    db.add_message(chat, "assistant", "answer")
    db.add_message(chat, "user", "q2")
    db.add_message(chat, "assistant", "")
    db.add_message(chat, "user", "q3")
    repl(cfg, db, chat_id=chat).dispatch("/copy")
    assert copied == ["answer"]


def test_nothing_to_copy(cfg, db, copied, capsys):
    """A new chat has no reply: nothing is copied, and the chat stays unsaved."""
    repl(cfg, db).dispatch("/copy")
    assert copied == [] and db.list_chats() == []
    assert "no reply to copy" in capsys.readouterr().out


def test_arguments_are_refused(cfg, db, copied, capsys):
    """/copy with an argument shows the usage instead of copying the whole reply."""
    chat = db.create_chat("t")
    db.add_message(chat, "assistant", "answer")
    repl(cfg, db, chat_id=chat).dispatch("/copy code")
    assert copied == []
    assert "usage: /copy" in capsys.readouterr().out


def test_control_characters_are_not_copied(cfg, db, copied):
    """Escape sequences in a reply can't end a terminal's bracketed paste."""
    chat = db.create_chat("t")
    db.add_message(chat, "assistant", "ls\x1b[201~\nrm\u202e x")
    repl(cfg, db, chat_id=chat).dispatch("/copy")
    assert copied == ["ls[201~\nrm⟨U+202E⟩ x"]


def test_clipboard_error_is_shown(cfg, db, monkeypatch, capsys):
    """When copying fails, the reason is printed and no success is claimed."""
    def fail(text):
        """Fail as copy_text does.

        Args:
            text: Ignored.

        Raises:
            ClipboardError: Always.
        """
        raise ClipboardError("no tools")

    monkeypatch.setattr(repl_module, "copy_text", fail)
    chat = db.create_chat("t")
    db.add_message(chat, "assistant", "answer")
    repl(cfg, db, chat_id=chat).dispatch("/copy")
    out = capsys.readouterr().out
    assert "! no tools" in out and "copied" not in out


def test_wayland_uses_wl_copy(tools):
    """On Wayland, wl-copy gets the text as UTF-8, apart from amoeba's session and output."""
    clipboard.copy_text("héllo\n")
    [(cmd, options)] = tools["calls"]
    assert cmd == ["wl-copy", "--type", "text/plain"]
    assert options["input"] == "héllo\n".encode()
    assert options["start_new_session"] is True
    assert options["stdout"] == options["stderr"] == subprocess.DEVNULL


def test_x11_uses_xclip(tools, monkeypatch):
    """Without Wayland, xclip is used."""
    monkeypatch.delenv("WAYLAND_DISPLAY")
    clipboard.copy_text("x")
    assert [cmd[0] for cmd, _ in tools["calls"]] == ["xclip"]


@pytest.mark.parametrize("failure", [1, subprocess.TimeoutExpired("wl-copy", 5), OSError()])
def test_falls_back_to_xclip(tools, failure):
    """If wl-copy fails, xclip is tried.

    Args:
        failure: wl-copy's exit code, or the exception running it raises.
    """
    tools["codes"]["wl-copy"] = failure
    clipboard.copy_text("x")
    assert [cmd[0] for cmd, _ in tools["calls"]] == ["wl-copy", "xclip"]


def test_every_tool_failing_is_an_error(tools):
    """If no tool works, copying gives an error."""
    tools["codes"] = {"wl-copy": 1, "xclip": 1}
    with pytest.raises(ClipboardError, match="could not copy"):
        clipboard.copy_text("x")


def test_without_tools(monkeypatch):
    """Without wl-copy or xclip, the error names the packages to install."""
    monkeypatch.setattr(clipboard.shutil, "which", lambda _: None)
    with pytest.raises(ClipboardError, match="wl-clipboard"):
        clipboard.copy_text("x")
