"""Shared fixtures: a throwaway database, a config, and a fake llama-server client."""

from __future__ import annotations

import pytest

from amoeba.config import Config
from amoeba.db import DB

# Smallest valid-looking PNG header: enough for sniff_image and data URLs.
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.fixture
def db(tmp_path):
    """Provide a database in a temporary folder, closed after the test.

    Yields:
        The open database.
    """
    d = DB(tmp_path / "chat.db")
    yield d
    d.close()


@pytest.fixture
def cfg(tmp_path):
    """Provide default settings with the data folder in a temporary folder.

    Returns:
        The settings.
    """
    return Config(data_dir=tmp_path)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Keep the user's real environment out of the tests."""
    for var in ("AMOEBA_URL", "AMOEBA_API_KEY", "LLAMA_ARG_API_KEY", "AMOEBA_CONFIG"):
        monkeypatch.delenv(var, raising=False)


def add_turns(db: DB, chat_id: int, n: int, size: int = 40, start: int = 0) -> list[int]:
    """Add user/assistant message pairs to a chat.

    Args:
        db: The database.
        chat_id: The chat.
        n: How many pairs to add.
        size: How many filler characters each message gets.
        start: The number of the first pair, used in the messages' text.

    Returns:
        The ids of the added messages, in order.
    """
    ids = []
    for i in range(start, start + n):
        ids.append(db.add_message(chat_id, "user", f"question {i} " + "q" * size))
        ids.append(db.add_message(chat_id, "assistant", f"answer {i} " + "a" * size))
    return ids


def add_image_message(db: DB, chat_id: int, text: str = "look at this", name: str = "img.png") -> int:
    """Add a user message with a small PNG attached.

    Args:
        db: The database.
        chat_id: The chat.
        text: The message text.
        name: The image's file name.

    Returns:
        The message's id.
    """
    mid = db.add_message(chat_id, "user", text)
    db.add_attachment(mid, "image", name, "image/png", data=PNG)
    return mid


class FakeClient:
    """Stands in for client.Client: records requests and replays scripted replies.

    Each reply is either a string (streamed as content) or an Exception to raise.

    Attributes:
        replies: The replies still to give, in order; "" once they run out.
        calls: Each request's messages and extra fields.
    """

    def __init__(self, *replies):
        """Create a client that gives these replies in order.

        Args:
            *replies: Strings to stream, or exceptions to raise.
        """
        self.replies = list(replies)
        self.calls: list[dict] = []

    def stream_chat(self, messages, **extra):
        """Record the request and stream the next scripted reply, as Client.stream_chat does.

        Args:
            messages: The request's messages.
            **extra: Further request fields.

        Yields:
            A progress event, the reply in 7-character pieces, then a done event.

        Raises:
            Exception: The next reply, if it is an exception.
        """
        self.calls.append({"messages": messages, **extra})
        reply = self.replies.pop(0) if self.replies else ""
        if isinstance(reply, Exception):
            raise reply
        yield "progress", {"processed": 10, "total": 10}
        for i in range(0, len(reply), 7):
            yield "content", reply[i:i + 7]
        yield "done", {"timings": None, "usage": None, "finish_reason": "stop"}


@pytest.fixture
def fake_client():
    """Provide the FakeClient class, for tests to create clients with their own replies.

    Returns:
        FakeClient.
    """
    return FakeClient
