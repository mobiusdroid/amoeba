"""A message sent while a background compaction runs waits for it to finish."""

from __future__ import annotations

import threading

from amoeba.repl import Repl


def test_message_waits_for_running_compaction(db, capsys):
    """A message is stored and sent only after a running compaction finishes."""
    chat_id = db.create_chat("t", None)
    release = threading.Event()
    worker = threading.Thread(target=lambda: release.wait(5), daemon=True)
    worker.start()

    r = Repl.__new__(Repl)                   # no terminal or server needed
    r.db, r.chat_id, r.pending = db, chat_id, []
    r.bg = {"thread": worker, "cancel": threading.Event(), "status": "compacting…",
            "result": None, "chat_id": chat_id}
    seen = {}
    add = db.add_message

    def add_message(*a, **k):
        """Record whether the compaction was still running, then store the message.

        Args:
            *a: DB.add_message's positional arguments.
            **k: Its keyword arguments.

        Returns:
            The message's id.
        """
        seen["compacting_when_saved"] = worker.is_alive()
        return add(*a, **k)
    db.add_message = add_message
    r.generate = lambda: seen.setdefault("compacting_when_sent", worker.is_alive())

    threading.Timer(0.3, release.set).start()   # the compaction finishes a little later
    r.send("hello")

    assert seen == {"compacting_when_saved": False, "compacting_when_sent": False}
    assert r.bg is None                       # its result was reported and cleared
    assert [m["content"] for m in db.messages(chat_id)] == ["hello"]
