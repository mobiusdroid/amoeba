"""Importing amoeba's own JSONL (amoeba-chat/1, see exporters.py and the README), or plain
OpenAI-format chats: one JSON object per line with a "messages" list.

The file may come from anywhere, so every value is checked before use (JSON can hold any
type anywhere), and each chat is read in full before anything is written: a malformed chat
is skipped whole and the rest imported. Images must be embedded as data URLs; links are
never downloaded. A chat already in the database (same id) is skipped, or replaced with
--update after the user said yes.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
import uuid as _uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote_to_bytes

from amoeba.attachments import MAX_FILE_BYTES, sniff_image
from amoeba.db import DB

FORMAT = "amoeba-chat/"
VERSION = 1
# Chats without an id (plain OpenAI files) get one computed from their messages, so
# importing the same file twice doesn't add them twice.
_ID_NAMESPACE = _uuid.UUID("5d0c5a3e-8f47-4c1e-9a52-6d0e3b7f1a90")
_DATA_URL = re.compile(r"data:([^;,]*)((?:;[^;,]*)*),", re.I)
_ATTACHED = re.compile(r"\[Attached file: ([^\n]*)\]\n(`{3,})\n")
_IMAGE_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif",
              "image/webp": ".webp", "image/bmp": ".bmp"}
MAX_NAME = 255      # file names and titles from the file are cut to a sane length
MAX_TITLE = 500
MAX_ATTACHMENTS = 100   # per message: a crafted one could hold hundreds of thousands


class Unreadable(Exception):
    """A line that can't be imported as a chat (the reason is the message)."""


@dataclass
class Chat:
    """One chat read from the file and checked, ready to be stored."""
    line: int
    id: str
    title: str
    system: str | None
    created: float | None
    updated: float | None
    messages: list[dict]
    summary: str | None = None
    summary_upto: int | None = None       # index into messages of the last one covered
    notes: Counter = field(default_factory=Counter)


# -- small checks for untrusted values ---------------------------------------------------------

def _storable(value) -> bool:
    """Whether every string in a parsed JSON value is real Unicode text. JSON can write half
    of a UTF-16 pair on its own ("\\ud800"), which Python accepts but the database can't
    store: found only when writing, it would stop an import halfway."""
    try:
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _str(value) -> str | None:
    return value if isinstance(value, str) and value else None


def _name(value) -> str | None:
    return _str(value) and value[:MAX_NAME]


def _int(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _time(value) -> float | None:
    """A timestamp from ISO 8601 text or a number of seconds (or milliseconds); None for
    anything else, including dates that don't exist or don't fit."""
    if isinstance(value, str):
        try:
            ts = datetime.fromisoformat(value.strip()).timestamp()
        except (ValueError, OverflowError, OSError):
            return None
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            ts = float(value)
        except OverflowError:              # an integer too large for a float
            return None
        if not math.isfinite(ts):          # 1e400 is infinity: dividing would never end
            return None
        while ts > 1e11:                   # milliseconds, microseconds, nanoseconds
            ts /= 1000
    else:
        return None
    if not (math.isfinite(ts) and ts > 0):
        return None
    try:                       # 9999-12-31T23:59-12:00 is in year 10000 here: can't be shown
        datetime.fromtimestamp(ts).astimezone()
    except (ValueError, OverflowError, OSError):
        return None
    return ts


def _numbers(value) -> dict | None:
    """The finite numeric fields of a JSON object (usage, timings), or None."""
    if not isinstance(value, dict):
        return None
    out = {k: v for k, v in value.items() if isinstance(k, str) and isinstance(v, (int, float))
           and not isinstance(v, bool) and math.isfinite(v)}
    return out or None


# -- attachments -------------------------------------------------------------------------------

def _unrender(text: str) -> tuple[str | None, str]:
    """(file name, file text) from "[Attached file: name]" and a code block, the way amoeba
    shows a text file to the model; (None, text) if the part isn't in that form."""
    m = _ATTACHED.match(text)
    if m:
        closing = "\n" + m.group(2)
        body = text[m.end():]
        if body.endswith(closing):
            return m.group(1), body[:-len(closing)]
        if body == m.group(2):                       # an empty file
            return m.group(1), ""
    return None, text


def _text_file(text: str, about: dict, notes: Counter) -> dict | None:
    parsed_name, body = _unrender(text)
    name = _name(about.get("name")) or _name(parsed_name) or "file.txt"
    if len(body.encode("utf-8", "replace")) > MAX_FILE_BYTES:
        notes["attached files larger than 50 MB skipped"] += 1
        return None
    return dict(kind="text", name=name, mime=_str(about.get("mime")) or "text/plain", text=body)


def _image(part: dict, about: dict, n: int, notes: Counter) -> dict | None:
    url = part.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    name = _name(about.get("name"))
    if not isinstance(url, str):
        notes["unreadable image parts skipped"] += 1
        return None
    m = _DATA_URL.match(url)
    if not m:
        # Never fetched: a link could be anything, and a chat file shouldn't make amoeba
        # contact a server. The image is kept as a placeholder, like one that is gone.
        notes["images given as links kept as placeholders (not downloaded)"] += 1
        return dict(kind="image", name=name or f"image-{n}", mime="")
    payload = url[m.end():]
    is_b64 = any(p.strip().lower() == "base64" for p in m.group(2).split(";"))
    if (len(payload) * 3 // 4 if is_b64 else len(payload)) > MAX_FILE_BYTES:
        notes["images larger than 50 MB skipped"] += 1
        return None
    try:
        data = base64.b64decode(payload) if is_b64 else unquote_to_bytes(payload)
    except (binascii.Error, ValueError):
        notes["unreadable images skipped"] += 1
        return None
    mime = sniff_image(data)       # the bytes decide, not what the file claims
    if not mime:
        notes["image parts that are not images skipped"] += 1
        return None
    return dict(kind="image", name=name or f"image-{n}{_IMAGE_EXT.get(mime, '')}", mime=mime,
                data=data)


# -- one chat ------------------------------------------------------------------------------------

def _message(msg: dict, about: dict, notes: Counter) -> dict | None:
    """A user or assistant message with its attachments, or None if nothing is left."""
    content = msg.get("content")
    if content is None:
        parts = []
    elif isinstance(content, str):
        parts = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        parts = content
    else:
        raise Unreadable("a message's content is neither text nor a list of parts")
    described = {}
    for a in about.get("attachments") if isinstance(about.get("attachments"), list) else []:
        if isinstance(a, dict) and _int(a.get("part")) is not None:
            described.setdefault(a["part"], a)
    texts, files, images = [], [], 0
    for i, part in enumerate(parts):
        if isinstance(part, str):                    # some tools write bare strings
            part = {"type": "text", "text": part}
        if not isinstance(part, dict):
            notes["unreadable message parts skipped"] += 1
            continue
        kind, a = part.get("type"), described.get(i, {})
        if len(files) >= MAX_ATTACHMENTS and (kind == "image_url" or a.get("kind")):
            notes[f"attachments past {MAX_ATTACHMENTS} in one message skipped"] += 1
            continue
        if kind == "text":
            text = part.get("text") if isinstance(part.get("text"), str) else ""
            if a.get("kind") == "text":
                f = _text_file(text, a, notes)
                files += [f] if f else []
            elif a.get("kind") == "image":           # an image that was no longer available
                files.append(dict(kind="image", name=_name(a.get("name")) or "image",
                                  mime=_str(a.get("mime")) or ""))
                images += 1
            else:
                texts.append(text)
        elif kind == "image_url":
            f = _image(part, a, images + 1, notes)
            if f:
                files.append(f)
                images += 1
        else:
            notes[f"{str(kind)[:30]!s} parts skipped (not supported)"] += 1
    text = "\n\n".join(texts)
    reasoning = _str(about.get("reasoning"))
    if not (text or files or reasoning):
        return None
    meta = {}
    if _str(about.get("finish_reason")):
        meta["finish_reason"] = about["finish_reason"]
    if about.get("interrupted") is True:
        meta["interrupted"] = True
    for key in ("usage", "timings"):
        if _numbers(about.get(key)):
            meta[key] = _numbers(about[key])
    return dict(role=msg["role"], content=text, reasoning=reasoning,
                model=_str(about.get("model")), created_at=_time(about.get("created_at")),
                uuid=_str(about.get("id")), meta=meta or None, files=files)


def _first_line(text: str, limit: int = 60) -> str:
    line = " ".join(text.split("\n", 1)[0].split())
    return line if len(line) <= limit else line[:limit - 1] + "…"


def parse_chat(rec, line: int) -> Chat:
    """Check one JSON line and turn it into a Chat. Raises Unreadable."""
    if not isinstance(rec, dict):
        raise Unreadable("not a JSON object")
    if not _storable(rec):
        raise Unreadable("contains text that isn't valid Unicode (a lone surrogate like \\ud800)")
    fmt = rec.get("format")
    if isinstance(fmt, str) and fmt.startswith(FORMAT):
        version = fmt[len(FORMAT):]
        if not (version.isdigit() and int(version) <= VERSION):
            raise Unreadable(f"written by a newer amoeba ({fmt[:40]}); update amoeba to import it")
    messages = rec.get("messages")
    if not isinstance(messages, list):
        raise Unreadable('no "messages" list')
    meta = rec.get("message_meta") if isinstance(rec.get("message_meta"), list) else []
    notes: Counter = Counter()
    system, out = [], []
    sources = []                 # for each user/assistant message in the file: its index in out
    for i, msg in enumerate(messages):
        about = meta[i] if i < len(meta) and isinstance(meta[i], dict) else {}
        role = msg.get("role") if isinstance(msg, dict) else None
        if role in ("system", "developer"):
            if out:
                notes["system messages in the middle of a chat skipped"] += 1
                continue
            content = msg.get("content")
            if isinstance(content, list):
                content = "\n\n".join(p["text"] for p in content
                                      if isinstance(p, dict) and isinstance(p.get("text"), str))
            if isinstance(content, str) and content.strip():
                system.append(content)
        elif role in ("user", "assistant"):
            m = _message(msg, about, notes)
            if m is None:
                notes["empty messages skipped"] += 1
            else:
                out.append(m)
            sources.append(len(out) - 1)
        else:
            notes[f"{str(role)[:30]} messages skipped (not supported)"] += 1

    messages_text = json.dumps(messages, sort_keys=True, default=str)
    cid = _str(rec.get("id"))
    cid = cid[:200] if cid else str(_uuid.uuid5(
        _ID_NAMESPACE, hashlib.sha256(messages_text.encode("utf-8", "replace")).hexdigest()))
    first_user = next((m["content"] for m in out if m["role"] == "user" and m["content"]), "")
    title = ((_str(rec.get("title")) or "").strip()[:MAX_TITLE] or _first_line(first_user)
             or "Imported chat")
    created = _time(rec.get("created_at")) or next(
        (m["created_at"] for m in out if m["created_at"]), None)
    updated = _time(rec.get("updated_at")) or next(
        (m["created_at"] for m in reversed(out) if m["created_at"]), None) or created
    chat = Chat(line, cid, title, "\n\n".join(system) or None, created, updated, out,
                notes=notes)

    summary, covers = _str(rec.get("summary")), _int(rec.get("summary_covers_messages"))
    if summary and summary.strip():
        if covers and 0 < covers <= len(sources) and sources[covers - 1] >= 0:
            chat.summary, chat.summary_upto = summary.strip(), sources[covers - 1]
        else:
            notes["summaries that don't match their chat's messages skipped"] += 1
    return chat


# -- the file ------------------------------------------------------------------------------------

def read_chats(path: Path) -> tuple[list[Chat], list[str]]:
    """The chats in a JSONL file, and a problem description for each line skipped."""
    chats, problems = [], []
    with open(path, "rb") as f:
        # Split on "\n" only: a JSON string can hold U+2028 and friends unescaped.
        for n, raw in enumerate(f, 1):
            if n == 1 and raw.startswith(b"\xef\xbb\xbf"):
                raw = raw[3:]
            if not raw.strip():
                continue
            if n == 1 and raw.lstrip().startswith(b"["):
                raise Unreadable("this is a JSON array, not JSONL: amoeba reads one chat per"
                                 " line (as `amoeba export chats --format jsonl` writes)")
            try:
                rec = json.loads(raw)
            except (ValueError, RecursionError):
                problems.append(f"line {n}: not valid JSON")
                continue
            try:
                chats.append(parse_chat(rec, n))
            except Unreadable as e:
                problems.append(f"line {n}: {e}")
            except (RecursionError, ValueError, TypeError, KeyError, AttributeError,
                    IndexError) as e:
                problems.append(f"line {n}: unreadable chat data ({e.__class__.__name__})")
    return chats, problems


# -- storing -------------------------------------------------------------------------------------

def already_present(db: DB, chats: list[Chat]) -> list[tuple]:
    """(existing chat row, Chat) for each chat whose id is already in the database."""
    return [(row, c) for c in chats if (row := db.find_chat_by_uuid(c.id))]


def import_chats(db: DB, chats: list[Chat], *, update: bool = False) -> dict:
    """Store the chats. A chat already present is skipped: the file could name one of your
    chats by its id and slip a summary or system prompt into its prompts. With update=True
    it is replaced whole (messages, title, system prompt, summary), after the caller has
    listed it and asked."""
    stats = {"imported": 0, "updated": 0, "skipped": 0, "empty": 0, "notes": Counter()}
    for c in chats:
        existing = db.find_chat_by_uuid(c.id)
        if existing and not update:
            stats["skipped"] += 1
            continue
        if not c.messages:
            stats["empty"] += 1
            continue
        # Each chat is stored whole or not at all: a failure halfway (or Ctrl+C) must not
        # leave half a chat, or with --update, a chat whose old messages are already gone.
        with db.transaction():
            if existing:
                # Replace the messages but keep the chat itself (its number, chat-only memories).
                chat_id = existing["id"]
                db.delete_messages(chat_id)
                db.update_chat(chat_id, title=c.title, system_prompt=c.system,
                               created_at=c.created or existing["created_at"],
                               updated_at=c.updated or existing["updated_at"],
                               context_start_id=0)
                db.set_summary(chat_id, None, 0)
            else:
                chat_id = db.create_chat(c.title, c.system, uuid=c.id, created_at=c.created,
                                         updated_at=c.updated)
            ids = []
            for m in c.messages:
                mid = db.add_message(chat_id, m["role"], m["content"], reasoning=m["reasoning"],
                                     model=m["model"], created_at=m["created_at"], uuid=m["uuid"],
                                     meta=m["meta"], touch=False)
                ids.append(mid)
                for f in m["files"]:
                    f = dict(f)
                    db.add_attachment(mid, f.pop("kind"), f.pop("name"), f.pop("mime"), **f)
            if c.summary and c.summary_upto is not None:
                db.set_summary(chat_id, c.summary, ids[c.summary_upto])
        stats["notes"].update(c.notes)
        stats["updated" if existing else "imported"] += 1
    return stats


# -- memories (what `amoeba export memories` writes) ------------------------------------------

def read_memories(path: Path) -> tuple[list[dict], list[str]]:
    """The memories in an amoeba memories export (a JSON list), checked: each is a dict with
    id, content (stripped), chat (the chat's id, or None for all chats) and times. Also a
    problem description for each entry skipped."""
    try:
        data = json.loads(Path(path).read_bytes().removeprefix(b"\xef\xbb\xbf"))
    except (ValueError, RecursionError):
        raise Unreadable("not valid JSON") from None
    if not isinstance(data, list):
        raise Unreadable("not a list of memories (as `amoeba export memories` writes)")
    out, problems = [], []
    for n, m in enumerate(data, 1):
        content = m.get("content") if isinstance(m, dict) else None
        if not isinstance(content, str) or not content.strip():
            problems.append(f"entry {n}: no memory text")
            continue
        if not _storable(m):
            problems.append(f"entry {n}: contains text that isn't valid Unicode"
                            " (a lone surrogate like \\ud800)")
            continue
        out.append({"id": _str(m.get("id")) and m["id"][:200], "content": content.strip(),
                    "chat": _str(m.get("chat_id")),
                    "created_at": _time(m.get("created_at")),
                    "updated_at": _time(m.get("updated_at"))})
    return out, problems


def new_memories(db: DB, memories: list[dict]) -> tuple[list[dict], Counter]:
    """The memories importing would add, each with "chat_row" (None for all chats), and
    why the others are left out. Left out: memories already here (same id, or the same text
    for the same chats), ones you deleted, and chat-only memories whose chat isn't here
    (made global they would go into every chat)."""
    out, why = [], Counter()
    have = {(m["chat_id"], m["content"].strip()) for m in db.memories(all_chats=True)}
    seen = set()
    for m in memories:
        if m["id"] and (m["id"] in seen or db.find_memory_by_uuid(m["id"])):
            why["already here"] += 1
            continue
        if m["id"] and db.memory_id_was_deleted(m["id"]):
            why["deleted in amoeba before"] += 1
            continue
        chat = db.find_chat_by_uuid(m["chat"]) if m["chat"] else None
        if m["chat"] and not chat:
            why["for chats that aren't here (import the chats first)"] += 1
            continue
        key = (chat["id"] if chat else None, m["content"])
        if key in have:
            why["already here"] += 1
            continue
        have.add(key)
        if m["id"]:
            seen.add(m["id"])
        out.append({**m, "chat_row": chat})
    return out, why


def import_memories(db: DB, memories: list[dict]) -> int:
    """Store memories that new_memories returned."""
    for m in memories:
        db.add_memory(m["content"], chat_id=m["chat_row"]["id"] if m["chat_row"] else None,
                      uuid=m["id"], created_at=m["created_at"], updated_at=m["updated_at"])
    return len(memories)
