"""A new chat (at startup, /new, `amoeba new`) is saved only when its first message is sent:
until then nothing about it is in the database, and leaving it leaves nothing behind."""

from __future__ import annotations

import pytest

from conftest import FakeClient

from amoeba import cli
from amoeba.repl import Repl


class Client(FakeClient):
    """A FakeClient with the server details Repl asks for.

    Attributes:
        props_error: Always None: the server is reachable.
    """

    def props(self, refresh=False):
        """Report no server properties.

        Args:
            refresh: Ignored.

        Returns:
            {}.
        """
        return {}

    props_error = None

    def n_ctx(self):
        """Report the server's context size.

        Returns:
            8192.
        """
        return 8192

    def vision(self):
        """Report vision support as unknown.

        Returns:
            None.
        """
        return None

    def model_name(self):
        """Report the model's name.

        Returns:
            "m".
        """
        return "m"


def repl(cfg, db, *replies, chat_id=None, **draft):
    """Create a Repl with a fake client.

    Args:
        cfg: The settings.
        db: The database.
        *replies: The replies the client gives.
        chat_id: The chat to open; None for a new one.
        **draft: The new chat's title and system_prompt.

    Returns:
        The Repl.
    """
    return Repl(cfg, db, Client(*replies), chat_id, **draft)


def counts(db):
    """Count the rows a chat could leave behind.

    Args:
        db: The database.

    Returns:
        The row count of chats, messages, memories and input_history.
    """
    q = lambda t: db.con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    return {t: q(t) for t in ("chats", "messages", "memories", "input_history")}


NOTHING = {"chats": 0, "messages": 0, "memories": 0, "input_history": 0}


def test_a_new_chat_is_not_saved_until_the_first_message(cfg, db, capsys):
    """A new chat, its title, prompt and typed input are saved only with the first message."""
    r = repl(cfg, db, "hi there")
    r.show_chat()
    assert "saved when you send the first message" in capsys.readouterr().out
    r.cmd_system("be brief")
    r.cmd_rename("My chat")
    r.history.store_string("/system be brief")
    assert counts(db) == NOTHING

    r.history.store_string("hello")
    r.send("hello", typed="hello")
    [chat] = db.list_chats(10)
    assert (chat["title"], db.get_chat(chat["id"])["system_prompt"]) == ("My chat", "be brief")
    assert [m["content"] for m in db.messages(chat["id"])] == ["hello", "hi there"]
    assert r.client.calls[0]["messages"][0] == {"role": "system", "content": "be brief"}
    # What was typed before the chat was saved is kept with it, and Up-arrow still works.
    assert db.inputs(chat["id"]) == ["hello", "/system be brief"]
    assert list(r.history.load_history_strings()) == ["hello", "/system be brief"]
    # The input that sent the first message is tied to it: /undo removes it again.
    r.cmd_undo("")
    assert db.inputs(chat["id"]) == ["/system be brief"]


def test_the_first_message_gets_the_usual_title(cfg, db):
    """A new chat is titled from the first line of its first message."""
    r = repl(cfg, db, "ok")
    r.send("what is a sarracenia?\nmore text")
    assert db.list_chats(1)[0]["title"] == "what is a sarracenia?"


def test_leaving_an_unsaved_chat_leaves_nothing(cfg, db):
    """Leaving an unsaved chat leaves nothing in the database."""
    old = db.create_chat("older chat")
    db.add_message(old, "user", "x")
    r = repl(cfg, db)
    r.cmd_system("be brief")
    r.cmd_rename("draft")
    r.history.store_string("typed but never sent")
    r.cmd_open(str(old))                                   # switching away
    assert r.chat_id == old and len(db.list_chats(10)) == 1
    r.cmd_new("another")                                   # and /new, then quitting
    r.cmd_new("")
    assert len(db.list_chats(10)) == 1 and db.inputs(old) == []


def test_new_starts_fresh(cfg, db):
    """/new on an unsaved chat starts over with no title, prompt or history."""
    r = repl(cfg, db)
    r.cmd_system("one")
    r.history.store_string("typed")
    r.cmd_new("")
    assert r.draft == {"title": "", "system_prompt": None}
    assert list(r.history.load_history_strings()) == []


def test_new_from_a_saved_chat_and_deleting_the_current_one(cfg, db, monkeypatch, capsys):
    """/new leaves a saved chat alone, and deleting the current chat goes to a new one."""
    saved = db.create_chat("saved")
    db.add_message(saved, "user", "x")
    r = repl(cfg, db, chat_id=saved)
    r.cmd_new("fresh")
    assert r.chat_id is None and r.draft["title"] == "fresh"
    assert db.get_chat(saved) is not None                  # an existing chat is untouched
    r.cmd_open(str(saved))
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    r.cmd_delete("")
    assert r.chat_id is None and db.list_chats(10) == []   # back on a new, unsaved chat
    assert "New chat" in capsys.readouterr().out


@pytest.mark.parametrize("command, arg, said", [
    ("history", "", "nothing in this chat yet"),
    ("context", "", "nothing in this chat yet"),
    ("context", "reset", "nothing in this chat yet"),
    ("summary", "", "nothing in this chat yet"),
    ("summary", "edit", "nothing in this chat yet"),
    ("summary", "clear", "nothing in this chat yet"),
    ("export", "", "nothing to export yet"),
    ("export", "jsonl", "nothing to export yet"),
    ("delete", "", "nothing to delete"),
    ("undo", "", "nothing to undo"),
    ("retry", "", "nothing to retry"),
    ("compact", "", "nothing to compact yet"),
    ("title", "", "nothing to title yet"),
    ("distill", "", "nothing to distill yet"),
])
def test_commands_on_an_unsaved_chat_save_nothing(cfg, db, capsys, tmp_path, monkeypatch,
                                                  command, arg, said):
    """Commands on an unsaved chat say there is nothing yet and save nothing."""
    monkeypatch.chdir(tmp_path)
    r = repl(cfg, db)
    r.commands[command](arg)
    assert said in capsys.readouterr().out
    assert counts(db) == NOTHING and list(tmp_path.glob("chat-*")) == []


def test_list_and_info_show_the_unsaved_chat(cfg, db, capsys):
    """/list and /info show the unsaved chat."""
    db.add_message(db.create_chat("older"), "user", "x")
    r = repl(cfg, db, title="draft")
    r.cmd_list("")
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("* new") and "not saved yet" in out
    assert "draft" in out and "older" in out
    r.cmd_info("")
    assert "new (not saved yet)" in capsys.readouterr().out


def test_chat_only_memory_needs_a_saved_chat(cfg, db, capsys):
    """A chat-only memory needs a saved chat; all-chat memories still work."""
    r = repl(cfg, db)
    r.cmd_remember("-c only here")
    assert "send a message first" in capsys.readouterr().out and counts(db) == NOTHING
    r.cmd_remember("everywhere")                            # all-chat memories still work
    assert [m["content"] for m in db.memories()] == ["everywhere"]


def test_memories_edit_never_makes_a_chat_only_memory_global(cfg, db, capsys):
    """/memories edit never turns a chat-only memory into a global one."""
    r = repl(cfg, db)
    seen = {}

    def editor(initial):
        """Stand in for the editor: add a chat-only and an all-chat memory.

        Args:
            initial: The text the editor opens with.

        Returns:
            The edited text.
        """
        seen["text"] = initial
        return initial.replace("=== new\n", "=== new chat\nmeant for this chat\n\n=== new\nfor all\n")
    r.editor = editor
    r.edit_memories()
    assert "This chat isn't saved yet" in seen["text"] and "' chat'" not in seen["text"]
    out = capsys.readouterr().out
    assert "not added" in out and "meant for this chat" in out
    assert [(m["content"], m["chat_id"]) for m in db.memories(all_chats=True)] == [("for all", None)]


def test_a_failed_reply_still_saves_the_chat_with_its_message(cfg, db, capsys):
    """When the reply fails, the chat and its message are still saved for /retry."""
    r = repl(cfg, db, RuntimeError("server down"))
    with pytest.raises(RuntimeError):
        r.send("hello")
    [chat] = db.list_chats(10)
    assert [m["content"] for m in db.messages(chat["id"])] == ["hello"]   # /retry can resend it


def test_amoeba_starts_on_a_new_chat(tmp_path, monkeypatch):
    """amoeba and `amoeba new` start on a new chat, with any title and prompt, saving nothing."""
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    from amoeba.db import DB
    d = DB(tmp_path / "data" / "chat.db")
    d.add_message(d.create_chat("earlier"), "user", "x")
    d.close()
    started = []

    class Fake:
        """Stands in for Repl: records how it was started."""

        def __init__(self, cfg, db, client, chat_id, title="", system_prompt=None):
            """Record the chat, title and system prompt it was started with.

            Args:
                cfg: The settings.
                db: The database.
                client: The server connection.
                chat_id: The chat to open, or None.
                title: The new chat's title.
                system_prompt: The new chat's system prompt.
            """
            started.append((chat_id, title, system_prompt))

        def run(self):
            """Do nothing instead of running the chat."""
    monkeypatch.setattr("amoeba.repl.Repl", Fake)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    assert cli.main(["--config", str(cfg)]) == 0
    assert cli.main(["--config", str(cfg), "new", "T", "--system", "S"]) == 0
    assert cli.main(["--config", str(cfg), "open", "1"]) == 0
    assert started == [(None, "", None), (None, "T", "S"), (1, "", None)]
    d = DB(tmp_path / "data" / "chat.db")
    assert len(d.list_chats(10)) == 1                      # `amoeba new` saved nothing yet
