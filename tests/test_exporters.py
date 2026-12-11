"""Exports (and the Open WebUI round trip)."""

from __future__ import annotations

import base64
import json

import pytest

from conftest import PNG, add_image_message

from amoeba import exporters, openwebui
from amoeba.db import DB


def make_chat(db):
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
    chat_id = db.create_chat("x")
    mid = db.add_message(chat_id, "user", "img")
    db.add_attachment(mid, "image", "gone.png", "image/png")
    exporters.export_markdown(db, [chat_id], tmp_path)
    assert "_(attachment gone.png unavailable)_" in next(tmp_path.glob("*.md")).read_text()


def test_slug():
    assert exporters._slug("Hello, World!") == "hello-world"
    assert exporters._slug("!!!") == "chat"
    assert len(exporters._slug("x" * 200)) == 50


def test_openwebui_round_trip(db, tmp_path):
    chat_id = make_chat(db)
    out = tmp_path / "owui.json"
    exporters.export_openwebui(db, [chat_id], out)
    items = json.loads(out.read_text())
    assert items[0]["title"] == "Trip: Ohio / 2026!" and items[0]["chat"]["system"] == "Be kind."

    other = DB(tmp_path / "other.db")
    stats = openwebui.import_chats(other, items, None, log=lambda *_: None)
    assert stats["imported"] == 1 and stats["summaries"] == 1 and stats["missing_files"] == 0
    new_id = other.list_chats()[0]["id"]
    before = [(m["role"], m["content"]) for m in db.messages(chat_id)]
    after = [(m["role"], m["content"]) for m in other.messages(new_id)]
    # Text attachments come back inlined into the message text.
    assert after[:-2] == before[:-2]
    assert after[-2][1].startswith("[Attached file: notes.txt]") and after[-2][1].endswith("read this")
    imgs = [a for v in other.attachments_for_chat(new_id).values() for a in v if a["kind"] == "image"]
    assert [a["data"] for a in imgs] == [PNG] * 3
    chat = other.get_chat(new_id)
    assert chat["summary"] == "the summary"
    assert chat["summary_upto_id"] == other.messages(new_id)[1]["id"]
    # Importing the same export again skips it.
    assert openwebui.import_chats(other, items, None, log=lambda *_: None)["skipped"] == 1
    other.close()


def test_export_memories(db, tmp_path):
    chat_id = db.create_chat()
    db.add_memory("global", created_at=10.0)
    db.add_memory("scoped", chat_id=chat_id, meta={"type": "x"})
    out = tmp_path / "mem.json"
    exporters.export_memories(db, out)
    data = json.loads(out.read_text())
    assert [d["content"] for d in data] == ["global", "scoped"]
    assert data[0]["chat_id"] is None and data[0]["created_at"] == 10
    assert data[1]["chat_id"] == db.get_chat(chat_id)["uuid"] and data[1]["meta"] == {"type": "x"}


# -- an Open WebUI export carries amoeba's current values, not the imported originals --
def _imported(db, params=None):
    from amoeba import openwebui
    msgs = {
        "m1": {"id": "m1", "parentId": None, "childrenIds": ["m2", "alt"], "role": "user",
               "content": "hi", "timestamp": 1700000000},
        "m2": {"id": "m2", "parentId": "m1", "childrenIds": [], "role": "assistant",
               "content": "hello", "timestamp": 1700000001, "contextSummary": "OLD SUMMARY"},
        "alt": {"id": "alt", "parentId": "m1", "childrenIds": [], "role": "assistant",
                "content": "other branch", "timestamp": 1700000002, "contextSummary": "BRANCH"},
    }
    item = {"id": "c9", "title": "t", "created_at": 1700000000, "updated_at": 1700000000,
            "chat": {"system": "OLD SYSTEM",
                     "params": params if params is not None else {"system": "OLD SYSTEM",
                                                                  "temperature": 0.3},
                     "history": {"currentId": "m2", "messages": msgs}}}
    openwebui.import_chats(db, [item], None, log=lambda *a: None)
    return db.list_chats()[0]["id"]


def _export(db, chat_id):
    from amoeba import openwebui
    return openwebui.export_chat(db, chat_id)


def test_unchanged_import_exports_its_system_prompt(db):
    body = _export(db, _imported(db))["chat"]
    assert body["system"] == body["params"]["system"] == "OLD SYSTEM"
    assert body["params"]["temperature"] == 0.3          # other settings are kept


@pytest.mark.parametrize("value", ["", None])            # /system none, /system -
def test_cleared_system_prompt_stays_cleared(db, value):
    chat = _imported(db)
    db.update_chat(chat, system_prompt=value)
    out = _export(db, chat)
    assert "OLD SYSTEM" not in json.dumps(out)
    assert "system" not in out["chat"] and out["chat"]["params"] == {"temperature": 0.3}


def test_changed_system_prompt_replaces_both_copies(db):
    chat = _imported(db)
    db.update_chat(chat, system_prompt="NEW")
    body = _export(db, chat)["chat"]
    assert body["system"] == body["params"]["system"] == "NEW"


def test_system_prompt_without_original_params(db):
    chat = _imported(db, params={})
    db.update_chat(chat, system_prompt="NEW")
    assert _export(db, chat)["chat"]["params"] == {"system": "NEW"}


def _summaries(out) -> dict:
    return {k: v["contextSummary"] for k, v in out["chat"]["history"]["messages"].items()
            if "contextSummary" in v}


def test_cleared_summary_stays_cleared(db):
    chat = _imported(db)
    db.set_summary(chat, None, 0)
    out = _export(db, chat)
    assert "OLD SUMMARY" not in json.dumps(out)
    assert _summaries(out) == {"alt": "BRANCH"}           # other branches are kept as they were


def test_replaced_summary_is_the_only_one(db):
    chat = _imported(db)
    first = db.messages(chat)[0]["id"]
    db.set_summary(chat, "NEW SUMMARY", first)
    out = _export(db, chat)
    assert "OLD SUMMARY" not in json.dumps(out)
    assert _summaries(out) == {"m2": "NEW SUMMARY", "alt": "BRANCH"}
