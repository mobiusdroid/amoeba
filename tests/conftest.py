"""Shared fixtures: a throwaway database, a config, and a fake llama-server client."""

from __future__ import annotations

import pytest

from amoeba.config import Config
from amoeba.db import DB

# Smallest valid-looking PNG header: enough for sniff_image and data URLs.
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.fixture
def db(tmp_path):
    d = DB(tmp_path / "chat.db")
    yield d
    d.close()


@pytest.fixture
def cfg(tmp_path):
    return Config(data_dir=tmp_path)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Keep the user's real environment out of the tests."""
    for var in ("AMOEBA_URL", "AMOEBA_API_KEY", "LLAMA_ARG_API_KEY", "AMOEBA_CONFIG"):
        monkeypatch.delenv(var, raising=False)


def add_turns(db: DB, chat_id: int, n: int, size: int = 40, start: int = 0) -> list[int]:
    """Add n user/assistant pairs; returns the message ids."""
    ids = []
    for i in range(start, start + n):
        ids.append(db.add_message(chat_id, "user", f"question {i} " + "q" * size))
        ids.append(db.add_message(chat_id, "assistant", f"answer {i} " + "a" * size))
    return ids


def add_image_message(db: DB, chat_id: int, text: str = "look at this", name: str = "img.png") -> int:
    mid = db.add_message(chat_id, "user", text)
    db.add_attachment(mid, "image", name, "image/png", data=PNG)
    return mid


class FakeClient:
    """Stands in for client.Client: records requests and replays scripted replies.

    Each reply is either a string (streamed as content) or an Exception to raise."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def stream_chat(self, messages, **extra):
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
    return FakeClient
