"""Exports."""

from __future__ import annotations

import base64
import json

import pytest

from conftest import PNG, add_image_message

from amoeba import exporters


def make_chat(db):
    """Create a chat with a system prompt, a summary, three images and a text file.

    Args:
        db: The database.

    Returns:
        The chat's id.
    """
    chat_id = db.create_chat("Trip: Ohio / 2026!", system_prompt="Be kind.")
    db.add_message(chat_id, "user", "hello")
    db.add_message(chat_id, "assistant", "hi there", model="gemma")
    for i in range(3):
        add_image_message(db, chat_id, f"photo {i}", f"p{i}.png")
        db.add_message(chat_id, "assistant", f"nice photo {i}", model="gemma")
    mid = db.add_message(chat_id, "user", "read this")
    db.add_attachment(mid, "text", "notes.txt", "text/plain", text="file text")
    db.add_message(chat_id, "assistant", "done", model="gemma")
    first_ids = [m["id"] for m in db.messages(chat_id)]
    db.set_summary(chat_id, "the summary", first_ids[1])
    return chat_id


def test_chat_ids_or_all(db):
    """Without ids every chat is exported, oldest first; given ids are kept."""
    a = db.create_chat(created_at=2.0)
    b = db.create_chat(created_at=1.0)
    assert exporters.chat_ids_or_all(db, None) == [b, a]
    assert exporters.chat_ids_or_all(db, [a]) == [a]


def test_jsonl_includes_every_image(db, tmp_path):
    """Exports are a full record: images_kept only applies to what is sent to the model."""
    chat_id = make_chat(db)
    db.create_chat("second")
    out = tmp_path / "out.jsonl"
    exporters.export_jsonl(db, exporters.chat_ids_or_all(db, None), out)
    lines = out.read_text().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert rec["title"] == "Trip: Ohio / 2026!" and rec["summary"] == "the summary"
    assert rec["summary_covers_messages"] == 2
    msgs = rec["messages"]
    assert msgs[0] == {"role": "system", "content": "Be kind."}
    urls = [p["image_url"]["url"] for m in msgs if isinstance(m["content"], list)
            for p in m["content"] if p["type"] == "image_url"]
    assert len(urls) == 3
    assert base64.b64decode(urls[0].split(",", 1)[1]) == PNG
    assert msgs[-2]["content"][0]["text"].startswith("[Attached file: notes.txt]")
    assert json.loads(lines[1])["messages"] == []
    assert chat_id


def test_markdown_export(db, tmp_path):
    """A Markdown export has the title, system prompt, summary, attachments and image files."""
    chat_id = make_chat(db)
    exporters.export_markdown(db, [chat_id], tmp_path / "md")
    stem = f"{chat_id:04d}-trip-ohio-2026"
    text = (tmp_path / "md" / f"{stem}.md").read_text()
    assert text.startswith("# Trip: Ohio / 2026!")
    assert "**System prompt:**" in text and "## Summary of the earlier conversation" in text
    assert "## Assistant (gemma)" in text and "<summary>Attached: notes.txt</summary>" in text
    images = sorted((tmp_path / "md" / f"{stem}_files").iterdir())
    assert len(images) == 3 and images[0].read_bytes() == PNG
    assert f"![p0.png]({stem}_files/{images[0].name})" in text


def test_markdown_missing_attachment(db, tmp_path):
    """An image without data is noted as unavailable in Markdown."""
    chat_id = db.create_chat("x")
    mid = db.add_message(chat_id, "user", "img")
    db.add_attachment(mid, "image", "gone.png", "image/png")
    exporters.export_markdown(db, [chat_id], tmp_path)
    assert "_(attachment gone.png unavailable)_" in next(tmp_path.glob("*.md")).read_text()


def test_slug():
    """Titles become short lowercase slugs, with "chat" when nothing is left."""
    assert exporters._slug("Hello, World!") == "hello-world"
    assert exporters._slug("!!!") == "chat"
    assert len(exporters._slug("x" * 200)) == 50


def test_export_memories(db, tmp_path):
    """Memories export with their chat's id, times and metadata."""
    chat_id = db.create_chat()
    db.add_memory("global", created_at=10.0)
    db.add_memory("scoped", chat_id=chat_id, meta={"type": "x"})
    out = tmp_path / "mem.json"
    exporters.export_memories(db, out)
    data = json.loads(out.read_text())
    assert [d["content"] for d in data] == ["global", "scoped"]
    assert data[0]["chat_id"] is None and data[0]["created_at"] == 10
    assert data[1]["chat_id"] == db.get_chat(chat_id)["uuid"] and data[1]["meta"] == {"type": "x"}
