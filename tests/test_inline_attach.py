"""@path attachments in a message, and the confirmation before sending them."""

from __future__ import annotations

import builtins

import pytest

from amoeba.repl import ask_yes, collect_inline


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Provide a work folder holding a text file and a binary file, as the current folder.

    Returns:
        The folder.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("hello")
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01binary")
    return tmp_path


def test_existing_file_is_found_with_its_full_path(files):
    """An @path to an existing file attaches it, named in the text by its file name."""
    text, found, errors = collect_inline("see @notes.txt please")
    assert text == "see notes.txt please"
    assert [(p, a.text) for p, a in found] == [(files / "notes.txt", "hello")]
    assert errors == []


def test_relative_path_is_shown_resolved(files):
    """A relative @path is shown as its resolved full path."""
    (files / "sub").mkdir()
    _, found, _ = collect_inline("@sub/../notes.txt")
    assert found[0][0] == files / "notes.txt"


def test_non_files_and_emails_are_left_alone(files):
    """Email addresses and @words that aren't files are left alone."""
    for msg in ("mail me@example.com", "@nobody here", "an @ sign", "@sub"):
        assert collect_inline(msg) == (msg, [], [])


def test_unreadable_file_is_an_error_and_stays_in_the_text(files):
    """A file that can't be attached gives an error and stays as written."""
    text, found, errors = collect_inline("look at @bin.dat")
    assert text == "look at @bin.dat" and found == [] and len(errors) == 1


@pytest.mark.parametrize("answer, default, result", [
    ("", True, True), ("y", True, True), ("YES", True, True),
    ("n", True, False), ("no", True, False), ("x", True, False),
    ("", False, False), ("y", False, True),
])
def test_ask_yes(monkeypatch, answer, default, result):
    """ask_yes accepts y and yes in any case, and Enter gives the default."""
    monkeypatch.setattr(builtins, "input", lambda q: answer)
    assert ask_yes("? ", default) is result


@pytest.mark.parametrize("exc", [EOFError, KeyboardInterrupt])
def test_ask_yes_ctrl_c_or_d_means_no(monkeypatch, exc):
    """Ctrl+C or Ctrl+D at a question means no."""
    def raise_(q):
        """Stand in for input(), pressing Ctrl+C or Ctrl+D.

        Args:
            q: The question.

        Raises:
            EOFError or KeyboardInterrupt: Always.
        """
        raise exc
    monkeypatch.setattr(builtins, "input", raise_)
    assert ask_yes("? ") is False


@pytest.mark.parametrize("answer", ["n", "", "x", None])   # no, Enter, other, Ctrl+D
def test_declining_sends_nothing_and_restores_the_input(files, monkeypatch, capsys, answer):
    """Anything but yes sends nothing and puts the input back in the prompt."""
    from amoeba.repl import Repl
    r = Repl.__new__(Repl)                   # no prompt session, database or server needed
    r.pending, r.next_default = [], ""
    r.db = None                              # any attempt to save the message would fail
    asked = []

    def fake_input(q):
        """Record the question and give the answer, or press Ctrl+D.

        Args:
            q: The question.

        Returns:
            The answer.

        Raises:
            EOFError: The answer is None.
        """
        asked.append(q)
        if answer is None:
            raise EOFError
        return answer
    monkeypatch.setattr(builtins, "input", fake_input)
    r.send("/x @notes.txt", typed="//x @notes.txt")
    assert r.next_default == "//x @notes.txt"
    out = capsys.readouterr().out
    assert str(files / "notes.txt") in out and "not sent" in out
    assert len(asked) == 1 and "[y/N]" in asked[0]


@pytest.mark.parametrize("answer", ["y", "yes", "Y"])
def test_only_yes_sends_the_files(files, monkeypatch, answer):
    """A yes sends the message with its files."""
    from amoeba.repl import Repl
    r = Repl.__new__(Repl)
    r.pending, r.next_default, r.chat_id, r.bg = [], "", 1, None
    sent = []

    class Stop(Exception):
        """Raised where the message would be saved, to end the test there."""

    class FakeDB:                            # stop right where the message would be saved
        """A database that records the message and stops."""

        def add_message(self, *a):
            """Record the message, then stop.

            Args:
                *a: DB.add_message's arguments.

            Raises:
                Stop: Always.
            """
            sent.append(a)
            raise Stop

    r.db = FakeDB()
    r.client = type("C", (), {"vision": lambda self: True})()
    asked = []
    monkeypatch.setattr(builtins, "input", lambda q: asked.append(q) or answer)
    with pytest.raises(Stop):
        r.send("look @notes.txt")
    assert len(sent) == 1 and "[y/N]" in asked[0]
