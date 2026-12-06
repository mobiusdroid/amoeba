"""Exports: Open WebUI JSON, generic JSONL (OpenAI message format), Markdown, memories."""

from __future__ import annotations

import json
import mimetypes
import re
from datetime import datetime
from pathlib import Path

from amoeba import openwebui
from amoeba.context import message_payload
from amoeba.db import DB, load_meta

FORMATS = ("openwebui", "jsonl", "markdown")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()[:50] or "chat"


def chat_ids_or_all(db: DB, ids: list[int] | None) -> list[int]:
    if ids:
        return ids
    return [c["id"] for c in sorted(db.list_chats(), key=lambda c: c["created_at"])]


def export_openwebui(db: DB, ids: list[int], out: Path):
    data = [openwebui.export_chat(db, i) for i in ids]
    out.write_text(json.dumps(data, ensure_ascii=False))


def export_jsonl(db: DB, ids: list[int], out: Path):
    with out.open("w") as fp:
        for chat_id in ids:
            chat = db.get_chat(chat_id)
            atts = db.attachments_for_chat(chat_id)
            messages = []
            if chat["system_prompt"]:
                messages.append({"role": "system", "content": chat["system_prompt"]})
            messages += [message_payload(m, atts.get(m["id"], [])) for m in db.messages(chat_id)]
            fp.write(json.dumps({
                "id": chat["uuid"], "title": chat["title"],
                "created_at": _iso(chat["created_at"]), "updated_at": _iso(chat["updated_at"]),
                "summary": chat["summary"], "summary_covers_messages": sum(
                    1 for m in db.messages(chat_id) if m["id"] <= (chat["summary_upto_id"] or 0)),
                "messages": messages,
            }, ensure_ascii=False) + "\n")


def export_markdown(db: DB, ids: list[int], outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    for chat_id in ids:
        chat = db.get_chat(chat_id)
        stem = f"{chat_id:04d}-{_slug(chat['title'])}"
        atts = db.attachments_for_chat(chat_id)
        lines = [f"# {chat['title'] or 'Untitled'}", "",
                 f"_Created {_iso(chat['created_at'])} · updated {_iso(chat['updated_at'])}_", ""]
        if chat["system_prompt"]:
            lines += ["**System prompt:**", "", chat["system_prompt"], ""]
        if chat["summary"]:
            lines += ["## Summary of the earlier conversation", "", chat["summary"], "", "---", ""]
        for m in db.messages(chat_id):
            label = "User" if m["role"] == "user" else f"Assistant ({m['model'] or 'model'})"
            lines += [f"## {label}", "", f"_{_iso(m['created_at'])}_", ""]
            for a in atts.get(m["id"], []):
                if a["kind"] == "image" and a["data"]:
                    ext = mimetypes.guess_extension(a["mime"]) or ".bin"
                    rel = Path(f"{stem}_files") / f"{a['id']}{ext}"
                    (outdir / rel).parent.mkdir(exist_ok=True)
                    (outdir / rel).write_bytes(a["data"])
                    lines += [f"![{a['name']}]({rel.as_posix()})", ""]
                elif a["kind"] == "text":
                    lines += [f"<details><summary>Attached: {a['name']}</summary>", "",
                              "```", a["text"] or "", "```", "", "</details>", ""]
                else:
                    lines += [f"_(attachment {a['name']} unavailable)_", ""]
            lines += [m["content"], ""]
        (outdir / f"{stem}.md").write_text("\n".join(lines))


def export_memories(db: DB, out: Path):
    data = []
    for m in db.memories(all_chats=True):
        chat = db.get_chat(m["chat_id"]) if m["chat_id"] else None
        data.append({
            "id": m["uuid"], "content": m["content"],
            "created_at": int(m["created_at"]), "updated_at": int(m["updated_at"]),
            "chat_id": chat["uuid"] if chat else None, "meta": load_meta(m),
        })
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
