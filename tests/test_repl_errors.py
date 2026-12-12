"""A failing command or message reports the error and keeps the chat session running."""

from __future__ import annotations

import pytest

from amoeba.repl import Repl


class FakeSession:
    """Stands in for the prompt session: gives scripted inputs, then Ctrl+D.

    Attributes:
        inputs: The inputs still to give.
        defaults: The default text each prompt was shown with.
    """

    def __init__(self, inputs):
        """Create a session that gives these inputs in order.

        Args:
            inputs: The inputs.
        """
        self.inputs, self.defaults = list(inputs), []

    def prompt(self, message, default=""):
        """Record the default text and give the next input.

        Args:
            message: The prompt (ignored).
            default: The text the prompt starts with.

        Returns:
            The next input.

        Raises:
            EOFError: No inputs are left.
        """
        self.defaults.append(default)
        if not self.inputs:
            raise EOFError
        return self.inputs.pop(0)


class FakeDB:
    """Stands in for the database: only counts messages.

    Attributes:
        count: The message count to report.
    """

    def __init__(self):
        """Create a database with no messages."""
        self.count = 0

    def message_count(self, chat_id):
        """Report the message count.

        Args:
            chat_id: The chat (ignored).

        Returns:
            count.
        """
        return self.count


def make_repl(inputs):
    """Create a Repl with a fake session and database and only /file and /quit.

    Args:
        inputs: The inputs the session gives.

    Returns:
        The Repl.
    """
    r = Repl.__new__(Repl)                   # no terminal, server or real database needed
    r.session, r.db, r.chat_id = FakeSession(inputs), FakeDB(), 1
    r.pending, r.next_default, r.bg, r.suggestion_count = [], "", None, 0
    r.banner = lambda: None
    r.commands = {"file": r.cmd_file, "quit": r.cmd_quit}
    return r


def test_command_error_is_reported_and_the_session_continues(capsys):
    """A failing command is reported and the next command still runs."""
    r = make_repl(["/file 'unclosed.txt", "/file", "/quit"])
    r.run()
    out = capsys.readouterr().out
    assert "/file failed: No closing quotation" in out
    assert "usage: /file" in out                                  # the next command ran


@pytest.mark.parametrize("exc", [PermissionError("[Errno 13] Permission denied: '/x'"),
                                 RuntimeError("")])
def test_any_command_error_is_caught(capsys, exc):
    """Any error from a command is reported, with the class name if it has no message."""
    r = make_repl(["/boom", "/quit"])

    def boom(arg):
        """A command that fails.

        Args:
            arg: The command's argument.

        Raises:
            The test's exception: Always.
        """
        raise exc
    r.commands["boom"] = boom
    r.run()
    out = capsys.readouterr().out
    assert "/boom failed: " + (str(exc) or "RuntimeError") in out


def test_failed_send_before_saving_puts_the_message_back(capsys):
    """A message that fails before it is stored goes back into the prompt."""
    r = make_repl(["hello @x", "/quit"])

    def send(text, typed=None):
        """Stand in for Repl.send, failing before storing anything.

        Args:
            text: The message.
            typed: The input as typed.

        Raises:
            OSError: Always.
        """
        raise OSError("disk on fire")
    r.send = send
    r.run()
    out = capsys.readouterr().out
    assert "sending failed: disk on fire" in out and "back in the prompt" in out
    assert r.session.defaults[1] == "hello @x"


def test_failed_send_after_saving_points_to_retry(capsys):
    """A message that fails after it is stored points to /retry."""
    r = make_repl(["hello", "/quit"])

    def send(text, typed=None):
        """Stand in for Repl.send, failing after storing the message.

        Args:
            text: The message.
            typed: The input as typed.

        Raises:
            ValueError: Always.
        """
        r.db.count += 1                      # the message was stored, then something failed
        raise ValueError("bad reply")
    r.send = send
    r.run()
    out = capsys.readouterr().out
    assert "sending failed: bad reply" in out and "/retry" in out
    assert r.session.defaults[1] == ""


def test_error_text_cannot_drive_the_terminal(capsys):
    """Control characters in an error message are removed before printing."""
    r = make_repl(["/boom", "/quit"])

    def boom(arg):
        """A command that fails.

        Args:
            arg: The command's argument.

        Raises:
            ValueError: Always.
        """
        raise ValueError("bad \x1b]52;c;eHg=\x07 name")
    r.commands["boom"] = boom
    r.run()
    assert "\x1b]52" not in capsys.readouterr().out


def test_ctrl_c_and_quit_still_work():
    """Ctrl+C in a command doesn't end the session, and /quit still does."""
    r = make_repl(["/boom", "/quit", "never reached"])

    def boom(arg):
        """A command that fails.

        Args:
            arg: The command's argument.

        Raises:
            KeyboardInterrupt: Always.
        """
        raise KeyboardInterrupt
    r.commands["boom"] = boom
    r.run()
    assert r.session.inputs == ["never reached"]


ESC = "\x1b]52;c;eHg=\x07"


@pytest.mark.parametrize("line", [f"/nosuch{ESC}", f"/boom{ESC} x"])
def test_typed_command_names_are_cleaned(capsys, line):
    """Control characters in typed command names are removed before printing."""
    r = make_repl([line, "/quit"])

    def boom(arg):
        """A command that fails.

        Args:
            arg: The command's argument.

        Raises:
            ValueError: Always.
        """
        raise ValueError("x")
    r.commands[f"boom{ESC}".lower()] = boom
    r.run()
    out = capsys.readouterr().out
    assert "\x1b]52" not in out and ("unknown command" in out or "failed" in out)


def test_image_and_export_paths_are_cleaned(capsys, tmp_path, monkeypatch):
    """Control characters in /image and /export paths are removed before printing."""
    from amoeba.db import DB
    monkeypatch.chdir(tmp_path)
    (tmp_path / f"note{ESC}.txt").write_text("text, not an image")
    r = make_repl([f"/image 'note{ESC}.txt'", f"/export jsonl 'out{ESC}.jsonl'", "/quit"])
    r.db = DB(tmp_path / "chat.db")
    r.chat_id = r.db.create_chat("t")
    r.commands.update(image=r.cmd_image, export=r.cmd_export)
    r.run()
    out = capsys.readouterr().out
    assert "is not an image" in out and "exported to" in out
    assert "\x1b]52" not in out
