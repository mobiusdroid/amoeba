"""amoeba's JSONL format (amoeba-chat/1): "messages" is plain OpenAI chat format, and
everything else about a message is in "message_meta", one entry per message."""

from __future__ import annotations

import base64
import json
from datetime import datetime

from conftest import PNG

from amoeba import exporters
from amoeba.attachments import render_text


def export(db, tmp_path, *ids):
    """Export chats to JSONL and read the records back.

    Args:
        db: The database.
        tmp_path: The folder to write the file in.
        *ids: The chats to export; all if none.

    Returns:
        The parsed records, one per chat.
    """
    out = tmp_path / "out.jsonl"
    exporters.export_jsonl(db, list(ids) or exporters.chat_ids_or_all(db, None), out)
    return [json.loads(line) for line in out.read_text().split("\n") if line]


def full_chat(db):
    """Create a chat with a system prompt, a summary, reply metadata and four attachments.

    Args:
        db: The database.

    Returns:
        The chat's id.
    """
    chat = db.create_chat("A chat", system_prompt="Be brief.")
    db.add_message(chat, "user", "hello", created_at=1_700_000_000)
    db.add_message(chat, "assistant", "hi", model="gemma-3", reasoning="greet back",
                   meta={"finish_reason": "stop", "usage": {"completion_tokens": 1},
                         "interrupted": True, "timings": {"predicted_n": 1},
                         "source_id": "imported-123", "something_internal": {"x": 1}})
    mid = db.add_message(chat, "user", "see attached")
    db.add_attachment(mid, "text", "notes.txt", "text/plain", text="file text")
    db.add_attachment(mid, "image", "photo.png", "image/png", data=PNG)
    db.add_attachment(mid, "image", "gone.png", "image/png")             # no longer available
    db.add_attachment(mid, "text", "more.md", "text/markdown", text="# more")
    db.add_message(chat, "assistant", "ok")
    db.set_summary(chat, "they said hello", db.messages(chat)[1]["id"])
    return chat


def test_top_level_fields(db, tmp_path):
    """A record has the format, id, title, times with offsets, and the summary."""
    chat = full_chat(db)
    [rec] = export(db, tmp_path, chat)
    assert rec["format"] == "amoeba-chat/1"
    assert rec["id"] == db.get_chat(chat)["uuid"] and rec["title"] == "A chat"
    for key in ("created_at", "updated_at"):
        assert datetime.fromisoformat(rec[key]).tzinfo is not None
    assert rec["summary"] == "they said hello" and rec["summary_covers_messages"] == 2


def test_messages_are_plain_openai_format(db, tmp_path):
    """Messages hold only OpenAI chat format fields."""
    [rec] = export(db, tmp_path, full_chat(db))
    for m in rec["messages"]:
        assert set(m) == {"role", "content"}
        assert m["role"] in ("system", "user", "assistant")
        if isinstance(m["content"], list):
            for part in m["content"]:
                if part["type"] == "text":
                    assert set(part) == {"type", "text"}
                else:
                    assert part["type"] == "image_url" and set(part) == {"type", "image_url"}
                    assert set(part["image_url"]) == {"url"}
        else:
            assert isinstance(m["content"], str)
    assert rec["messages"][0] == {"role": "system", "content": "Be brief."}
    assert rec["messages"][1] == {"role": "user", "content": "hello"}


def test_meta_lines_up_with_messages(db, tmp_path):
    """message_meta has one entry per message, in the same order."""
    chat = full_chat(db)
    [rec] = export(db, tmp_path, chat)
    meta = rec["message_meta"]
    assert len(meta) == len(rec["messages"]) == 5
    assert meta[0] == {}                                        # the system prompt
    stored = db.messages(chat)
    assert [m["id"] for m in meta[1:]] == [m["uuid"] for m in stored]
    assert datetime.fromisoformat(meta[1]["created_at"]).timestamp() == 1_700_000_000


def test_reply_meta_keeps_model_reasoning_and_generation_info_only(db, tmp_path):
    """A reply's meta keeps model, reasoning and generation info, and nothing internal."""
    [rec] = export(db, tmp_path, full_chat(db))
    reply = rec["message_meta"][2]
    assert reply["model"] == "gemma-3" and reply["reasoning"] == "greet back"
    assert reply["finish_reason"] == "stop" and reply["interrupted"] is True
    assert reply["usage"] == {"completion_tokens": 1} and reply["timings"] == {"predicted_n": 1}
    assert "source_id" not in reply and "something_internal" not in reply
    assert "model" not in rec["message_meta"][1] and "reasoning" not in rec["message_meta"][1]


def test_attachments_are_parts_and_meta_says_which(db, tmp_path):
    """Attachments are message parts, and meta says which part is which file."""
    [rec] = export(db, tmp_path, full_chat(db))
    parts = rec["messages"][3]["content"]
    about = rec["message_meta"][3]["attachments"]
    # attached text (in attachment order), then the message, then images
    assert [p["type"] for p in parts] == ["text", "text", "text", "text", "image_url"]
    assert parts[0]["text"] == render_text("notes.txt", "file text")
    assert parts[1]["text"].startswith("[An image (gone.png)") and "no longer available" in parts[1]["text"]
    assert parts[2]["text"] == render_text("more.md", "# more")
    assert parts[3]["text"] == "see attached"
    url = parts[4]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,") and base64.b64decode(url.split(",", 1)[1]) == PNG
    assert about == [
        {"part": 0, "kind": "text", "name": "notes.txt", "mime": "text/plain"},
        {"part": 1, "kind": "image", "name": "gone.png", "mime": "image/png", "available": False},
        {"part": 2, "kind": "text", "name": "more.md", "mime": "text/markdown"},
        {"part": 4, "kind": "image", "name": "photo.png", "mime": "image/png"},
    ]
    described = {a["part"] for a in about}
    assert [i for i in range(len(parts)) if i not in described] == [3]   # the message text


def test_message_without_text_still_has_its_text_part(db, tmp_path):
    """A message without text still has its text part, so part numbers stay right."""
    chat = db.create_chat("t")
    mid = db.add_message(chat, "user", "")
    db.add_attachment(mid, "image", "p.png", "image/png", data=PNG)
    [rec] = export(db, tmp_path, chat)
    assert rec["messages"][0]["content"][0] == {"type": "text", "text": ""}
    assert rec["message_meta"][0]["attachments"] == [
        {"part": 1, "kind": "image", "name": "p.png", "mime": "image/png"}]


def test_chat_without_system_prompt_or_messages(db, tmp_path):
    """An empty chat exports with empty lists and no summary."""
    chat = db.create_chat("empty")
    [rec] = export(db, tmp_path, chat)
    assert rec["messages"] == [] and rec["message_meta"] == []
    assert rec["summary"] is None and rec["summary_covers_messages"] == 0


def test_every_chat_is_exactly_one_line_for_any_reader(db, tmp_path):
    """Each chat is exactly one line, even for readers that split on Unicode line breaks."""
    chat = db.create_chat("title with breaks\x85")
    text = "multi\nline\r\nand     \x85 \x0b \x0c \x1c \x1d \x1e ünïcödé 日本 👨‍👩‍👧"
    db.add_message(chat, "user", text)
    db.create_chat("second")
    out = tmp_path / "out.jsonl"
    exporters.export_jsonl(db, exporters.chat_ids_or_all(db, None), out)
    raw = out.read_text()
    assert len(raw.splitlines()) == 2                       # the strictest line splitter
    first = json.loads(raw.splitlines()[0])
    assert first["messages"][0]["content"] == text and first["title"].startswith("title ")
    assert "ünïcödé 日本" in raw                            # readable text stays readable


def test_sending_to_the_model_is_unchanged(db):
    """The export's format doesn't change what is sent to the model."""
    # The export builds its own messages; what is sent (and the prompt cache) is untouched.
    from amoeba.context import message_payload
    chat = db.create_chat("t")
    mid = db.add_message(chat, "user", "read this")
    db.add_attachment(mid, "text", "notes.txt", "text/plain", text="file text")
    m = db.messages(chat)[0]
    sent = message_payload(m, db.attachments_for_chat(chat)[mid])
    assert sent == {"role": "user",
                    "content": render_text("notes.txt", "file text") + "\n\nread this"}


def test_export_chats_defaults_to_jsonl(tmp_path, monkeypatch):
    """`amoeba export chats` writes JSONL by default."""
    from amoeba import cli
    from amoeba.db import DB
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    cfg.chmod(0o600)
    d = DB(tmp_path / "data" / "chat.db")
    d.add_message(d.create_chat("t"), "user", "hi")
    d.close()
    assert cli.main(["--config", str(cfg), "export", "chats"]) == 0
    [out] = tmp_path.glob("amoeba-chats-*.jsonl")
    assert json.loads(out.read_text())["format"] == "amoeba-chat/1"
