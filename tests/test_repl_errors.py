"""A failing command or message reports the error and keeps the chat session running."""

from __future__ import annotations

import pytest

from amoeba.repl import Repl


class FakeSession:
    def __init__(self, inputs):
        self.inputs, self.defaults = list(inputs), []

    def prompt(self, message, default=""):
        self.defaults.append(default)
        if not self.inputs:
            raise EOFError
        return self.inputs.pop(0)


class FakeDB:
    def __init__(self):
        self.count = 0

    def message_count(self, chat_id):
        return self.count


def make_repl(inputs):
    r = Repl.__new__(Repl)                   # no terminal, server or real database needed
    r.session, r.db, r.chat_id = FakeSession(inputs), FakeDB(), 1
    r.pending, r.next_default, r.bg, r.suggestion_count = [], "", None, 0
    r.banner = r.cleanup_empty = lambda: None
    r.commands = {"file": r.cmd_file, "quit": r.cmd_quit}
    return r


def test_command_error_is_reported_and_the_session_continues(capsys):
    r = make_repl(["/file 'unclosed.txt", "/file", "/quit"])
    r.run()
    out = capsys.readouterr().out
    assert "/file failed: No closing quotation" in out
    assert "usage: /file" in out                                  # the next command ran


@pytest.mark.parametrize("exc", [PermissionError("[Errno 13] Permission denied: '/x'"),
                                 RuntimeError("")])
def test_any_command_error_is_caught(capsys, exc):
    r = make_repl(["/boom", "/quit"])

    def boom(arg):
        raise exc
    r.commands["boom"] = boom
    r.run()
    out = capsys.readouterr().out
    assert "/boom failed: " + (str(exc) or "RuntimeError") in out


def test_failed_send_before_saving_puts_the_message_back(capsys):
    r = make_repl(["hello @x", "/quit"])

    def send(text, typed=None):
        raise OSError("disk on fire")
    r.send = send
    r.run()
    out = capsys.readouterr().out
    assert "sending failed: disk on fire" in out and "back in the prompt" in out
    assert r.session.defaults[1] == "hello @x"


def test_failed_send_after_saving_points_to_retry(capsys):
    r = make_repl(["hello", "/quit"])

    def send(text, typed=None):
        r.db.count += 1                      # the message was stored, then something failed
        raise ValueError("bad reply")
    r.send = send
    r.run()
    out = capsys.readouterr().out
    assert "sending failed: bad reply" in out and "/retry" in out
    assert r.session.defaults[1] == ""


def test_error_text_cannot_drive_the_terminal(capsys):
    r = make_repl(["/boom", "/quit"])

    def boom(arg):
        raise ValueError("bad \x1b]52;c;eHg=\x07 name")
    r.commands["boom"] = boom
    r.run()
    assert "\x1b]52" not in capsys.readouterr().out


def test_ctrl_c_and_quit_still_work():
    r = make_repl(["/boom", "/quit", "never reached"])

    def boom(arg):
        raise KeyboardInterrupt
    r.commands["boom"] = boom
    r.run()
    assert r.session.inputs == ["never reached"]
