"""Exports: Open WebUI JSON, generic JSONL (OpenAI message format), Markdown, memories."""

from __future__ import annotations

import html
import json
import mimetypes
import re
from datetime import datetime
from pathlib import Path

from amoeba import openwebui
from amoeba.context import message_payload
from amoeba.db import DB, load_meta
from amoeba.private import open_private, private_dir, write_private

FORMATS = ("openwebui", "jsonl", "markdown")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()[:50] or "chat"


# Titles, model names and attachment names can come from imported files, so in a Markdown
# export they are escaped: as written, "<img src=x onerror=...>" would run in viewers that
# render HTML. (Message text, system prompts and summaries are Markdown and stay as written.)

def _md(text) -> str:
    """One line of plain text for Markdown: no HTML, no links/images/emphasis/code."""
    text = " ".join(str(text or "").split())
    return html.escape(re.sub(r"([\\`*_\[\]])", r"\\\1", text))


def _html(text) -> str:
    """One line of plain text inside an HTML tag (Markdown isn't processed there)."""
    return html.escape(" ".join(str(text or "").split()))


def _fence(text: str) -> str:
    """A code fence the text can't close: longer than any run of backticks in it."""
    fence = "```"
    while fence in text:
        fence += "`"
    return fence


def chat_ids_or_all(db: DB, ids: list[int] | None) -> list[int]:
    if ids:
        return ids
    return [c["id"] for c in sorted(db.list_chats(), key=lambda c: c["created_at"])]


def export_openwebui(db: DB, ids: list[int], out: Path):
    data = [openwebui.export_chat(db, i) for i in ids]
    write_private(out, json.dumps(data, ensure_ascii=False))


def export_jsonl(db: DB, ids: list[int], out: Path):
    with open_private(out) as fp:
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
    private_dir(outdir)
    for chat_id in ids:
        chat = db.get_chat(chat_id)
        stem = f"{chat_id:04d}-{_slug(chat['title'])}"
        atts = db.attachments_for_chat(chat_id)
        lines = [f"# {_md(chat['title']) or 'Untitled'}", "",
                 f"_Created {_iso(chat['created_at'])} · updated {_iso(chat['updated_at'])}_", ""]
        if chat["system_prompt"]:
            lines += ["**System prompt:**", "", chat["system_prompt"], ""]
        if chat["summary"]:
            lines += ["## Summary of the earlier conversation", "", chat["summary"], "", "---", ""]
        for m in db.messages(chat_id):
            label = "User" if m["role"] == "user" else f"Assistant ({_md(m['model']) or 'model'})"
            lines += [f"## {label}", "", f"_{_iso(m['created_at'])}_", ""]
            for a in atts.get(m["id"], []):
                if a["kind"] == "image" and a["data"]:
                    ext = mimetypes.guess_extension(a["mime"]) or ".bin"
                    rel = Path(f"{stem}_files") / f"{a['id']}{ext}"
                    private_dir(outdir / rel.parent)
                    write_private(outdir / rel, a["data"])
                    lines += [f"![{_md(a['name'])}]({rel.as_posix()})", ""]
                elif a["kind"] == "text":
                    fence = _fence(a["text"] or "")
                    lines += [f"<details><summary>Attached: {_html(a['name'])}</summary>", "",
                              fence, a["text"] or "", fence, "", "</details>", ""]
                else:
                    lines += [f"_(attachment {_md(a['name'])} unavailable)_", ""]
            lines += [m["content"], ""]
        write_private(outdir / f"{stem}.md", "\n".join(lines))


def export_memories(db: DB, out: Path):
    data = []
    for m in db.memories(all_chats=True):
        chat = db.get_chat(m["chat_id"]) if m["chat_id"] else None
        data.append({
            "id": m["uuid"], "content": m["content"],
            "created_at": int(m["created_at"]), "updated_at": int(m["updated_at"]),
            "chat_id": chat["uuid"] if chat else None, "meta": load_meta(m),
        })
    write_private(out, json.dumps(data, indent=2, ensure_ascii=False))
