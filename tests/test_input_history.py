"""Up-arrow history: kept per chat in the database, deleted with its chat (and with the
message it sent), trimmed, and not kept at all with input_history = false."""

from __future__ import annotations

import asyncio

import pytest

from amoeba import repl
from amoeba.config import Config
from amoeba.db import DB
from amoeba.repl import ChatHistory, Repl, chat_history


def loaded(h: ChatHistory) -> list[str]:
    """What Up-arrow offers at the next prompt, most recent first (as prompt_toolkit loads it)."""
    async def collect():
        return [s async for s in h.load()]
    return asyncio.run(collect())


def typed(h: ChatHistory, *texts):
    for t in texts:
        h.append_string(t)          # what prompt_toolkit does when you press Enter


def test_each_chat_has_its_own_history(db):
    a, b = db.create_chat("a"), db.create_chat("b")
    h = ChatHistory(db, a)
    typed(h, "first in a", "second in a")
    h.switch(b)
    assert loaded(h) == []
    typed(h, "in b")
    h.switch(a)
    assert loaded(h) == ["second in a", "first in a"]
    h.switch(b)
    assert loaded(h) == ["in b"]


def test_history_is_kept_between_sessions(db):
    chat = db.create_chat()
    typed(ChatHistory(db, chat), "hello", "multi\nline\n")
    assert loaded(ChatHistory(db, chat)) == ["multi\nline\n", "hello"]


def test_deleting_a_chat_deletes_only_its_history(db):
    a, b = db.create_chat("a"), db.create_chat("b")
    typed(ChatHistory(db, a), "secret in a", "/rename also in a")
    typed(ChatHistory(db, b), "kept in b")
    db.delete_chat(a)
    assert loaded(ChatHistory(db, a)) == [] and loaded(ChatHistory(db, b)) == ["kept in b"]


def test_deleted_history_is_gone_from_the_database_file(tmp_path):
    db = DB(tmp_path / "chat.db")
    chat = db.create_chat()
    typed(ChatHistory(db, chat), "zebra-unicorn-secret " * 20)
    db.delete_chat(chat)
    db.close()
    for f in tmp_path.iterdir():
        assert b"zebra-unicorn-secret" not in f.read_bytes(), f.name


def test_undo_deletes_the_input_that_sent_the_message(db):
    chat = db.create_chat()
    h = ChatHistory(db, chat)
    typed(h, "/system be brief", "my question")
    h.link("my question", db.add_message(chat, "user", "my question"))
    r = Repl.__new__(Repl)
    r.db, r.chat_id, r.pending, r.next_default, r.history = db, chat, [], "", h
    r.cmd_undo("")
    assert r.next_default == "my question"            # back in the prompt, not in Up-arrow
    assert loaded(h) == ["/system be brief"]


def test_only_the_input_that_sent_a_message_is_linked(db):
    chat = db.create_chat()
    h = ChatHistory(db, chat)
    typed(h, "something else")
    h.link("my question", db.add_message(chat, "user", "my question"))   # e.g. from /edit
    db.delete_messages(chat)
    assert loaded(ChatHistory(db, chat)) == ["something else"]


def test_inputs_with_trailing_space_and_slash_slash_are_linked(db):
    chat = db.create_chat()
    h = ChatHistory(db, chat)
    typed(h, "//etc/hosts is odd  \n")
    h.link("//etc/hosts is odd", db.add_message(chat, "user", "/etc/hosts is odd"))
    db.delete_messages(chat)
    assert loaded(ChatHistory(db, chat)) == []


def test_history_is_trimmed_per_chat(db, monkeypatch):
    monkeypatch.setattr(repl, "HISTORY_KEEP", 3)
    a, b = db.create_chat("a"), db.create_chat("b")
    typed(ChatHistory(db, b), "b1")
    typed(ChatHistory(db, a), *[f"a{i}" for i in range(10)])
    assert loaded(ChatHistory(db, a)) == ["a9", "a8", "a7"]
    assert loaded(ChatHistory(db, b)) == ["b1"]


def test_disabled_history_stores_nothing_and_deletes_what_was_stored(db, tmp_path):
    chat = db.create_chat()
    typed(ChatHistory(db, chat), "stored earlier")
    h = chat_history(Config(data_dir=tmp_path, input_history=False), db, chat)
    assert loaded(h) == [] and db.inputs(chat) == []
    typed(h, "this session only")
    other = db.create_chat()
    h.switch(other)
    assert loaded(h) == []                             # still per chat
    h.switch(chat)
    assert loaded(h) == ["this session only"] and db.inputs(chat) == []


def test_the_old_history_file_is_left_alone_and_mentioned(db, tmp_path, capsys):
    old = tmp_path / "input_history"
    old.write_text("+old secret\n")
    cfg = Config(data_dir=tmp_path)
    chat = db.create_chat()
    chat_history(cfg, db, chat)
    chat_history(Config(data_dir=tmp_path, input_history=False), db, chat)

    class Client:
        props_error = "offline"
        def props(self):
            return {}
    r = Repl.__new__(Repl)
    r.cfg, r.db, r.client, r.chat_id, r.markdown = cfg, db, Client(), chat, False
    r.banner()
    out = capsys.readouterr().out
    assert old.read_text() == "+old secret\n"
    assert "is no longer used" in out and f"rm {old}" in out
    old.unlink()
    r.banner()
    assert "no longer used" not in capsys.readouterr().out


def test_a_real_prompt_recalls_only_the_current_chat(db):
    """Through prompt_toolkit itself: Enter stores, Up recalls, a chat switch takes effect."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    a, b = db.create_chat("a"), db.create_chat("b")
    h = ChatHistory(db, a)
    with create_pipe_input() as inp:
        session = PromptSession(history=h, input=inp, output=DummyOutput())

        def ask(keys):
            inp.send_text(keys)
            return session.prompt("> ")

        assert ask("typed in a\r") == "typed in a"
        assert ask("\x1b[A\r") == "typed in a"            # Up recalls it in chat a
        h.switch(b)
        assert ask("\x1b[A\r") == ""                      # nothing to recall in chat b
        assert ask("typed in b\r") == "typed in b"
        h.switch(a)
        assert ask("\x1b[A\r") == "typed in a"
    assert db.inputs(a) == ["typed in a"] and db.inputs(b) == ["typed in b"]


def test_sending_links_the_input_so_undo_removes_it(db, cfg, fake_client):
    class Client(fake_client):
        def n_ctx(self):
            return 8192

        def model_name(self):
            return "m"

        def vision(self):
            return None

    from amoeba.context import Estimator
    chat = db.create_chat("t")
    r = Repl.__new__(Repl)
    r.cfg, r.db, r.client, r.chat_id = cfg, db, Client("a reply"), chat
    r.est, r.markdown, r.pending, r.next_default, r.bg = Estimator(), False, [], "", None
    r.history = ChatHistory(db, chat)
    typed(r.history, "//slash text \n")
    r.send("/slash text", typed="//slash text")
    assert [m["content"] for m in db.messages(chat)] == ["/slash text", "a reply"]
    assert loaded(r.history) == ["//slash text \n"]   # loaded, as at the next prompt
    r.cmd_undo("")
    assert db.messages(chat) == [] and loaded(r.history) == []


def test_switching_chats_in_the_repl_switches_the_history(db, cfg, capsys):
    a, b = db.create_chat("a"), db.create_chat("b")
    r = Repl.__new__(Repl)
    r.cfg, r.db, r.chat_id, r.markdown, r.history = cfg, db, a, False, ChatHistory(db, a)
    typed(r.history, "in a")
    assert loaded(r.history) == ["in a"]
    r.cmd_open(str(b))
    assert loaded(r.history) == []
    r.cmd_open(str(a))
    assert loaded(r.history) == ["in a"]
