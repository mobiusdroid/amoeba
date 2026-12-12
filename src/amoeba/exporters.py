"""Exports: amoeba's JSONL (OpenAI message format + message_meta), Markdown, memories."""

from __future__ import annotations

import bisect
import html
import json
import mimetypes
import os
import re
import string
from datetime import datetime
from pathlib import Path

from amoeba.attachments import data_url, render_text
from amoeba.db import DB, load_meta
from amoeba.private import open_dir, open_private, refuse_link, write_private

FORMATS = ("jsonl", "markdown")


def _iso(ts: float) -> str | None:
    """Format a stored time as ISO 8601 text.

    Args:
        ts: A Unix timestamp, or any stored value.

    Returns:
        The local time with its offset, or None if it can't be shown as a date (a bad
        value must not make the whole export fail).
    """
    try:
        return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")
    except (ValueError, OverflowError, OSError, TypeError):
        return None


def _slug(text: str) -> str:
    """Turn a title into a short, safe file name part.

    Args:
        text: The title.

    Returns:
        Lowercase letters, digits and dashes, at most 50 characters; "chat" if nothing is
        left.
    """
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()[:50] or "chat"


# Everything in a Markdown export can come from someone else: an imported chat, or a model
# reply steered by an attached file. Viewers that render HTML would run "<img src=x
# onerror=...>" as written, and any viewer loads a Markdown image as soon as the file is
# opened, which can send text to another site in its URL.
#
# - Titles, model names and attachment names are one line of plain text (_md, _html).
# - Message text, system prompts and summaries stay Markdown, made inert by _inert().

def _md(text) -> str:
    """Make one line of plain text for Markdown: no HTML, no links/images/emphasis/code.

    Args:
        text: The text; None gives "".

    Returns:
        The text on one line, with Markdown characters escaped and HTML as entities.
    """
    text = " ".join(str(text or "").split())
    return html.escape(re.sub(r"([\\`*_\[\]])", r"\\\1", text))


def _html(text) -> str:
    """Make one line of plain text for inside an HTML tag (Markdown isn't processed there).

    Args:
        text: The text; None gives "".

    Returns:
        The text on one line, with HTML as entities.
    """
    return html.escape(" ".join(str(text or "").split()))


def _fence(text: str) -> str:
    """Make a code fence the text can't close: longer than any run of backticks in it.

    Args:
        text: The code to fence.

    Returns:
        The fence, at least three backticks.
    """
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


# What _inert() guarantees: every '<' is escaped unless it is inside a code block or code
# span that any CommonMark viewer will also see as code. Where amoeba and a viewer could
# disagree, the result is only cosmetic (a visible "&lt;" or "\`"), never live HTML:
#
# - Code blocks are written again with amoeba's own fence, at the left margin and longer
#   than any backtick run inside, so they can't end early or be read as anything else.
#   Fence lines are recognised at any indentation (more than CommonMark does): treating
#   text as code is always safe.
# - Code spans are kept only on one line and without '|' (a table cell boundary). Every
#   other backtick is escaped, so a viewer can't pair it with one of the kept spans.
# - Outside code, '<' and '&' become entities, "![" becomes "\![" (a link, not an image
#   that loads by itself), and link targets with a scheme other than http, https or mailto
#   are broken ("]\(" or "]\:"), so they show as text.
#
# Everything runs in O(n log n): hostile text can't make an export hang.

_FENCE_LINE = re.compile(r"[ \t]*(`{3,}|~{3,})(.*)")
_LANG = re.compile(r"[\w+#.-]{1,30}")
_PUNCT = frozenset(string.punctuation)
_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
_SPACES = re.compile(r"[ \t]*")
_DEST_READ = 200
_DEST = re.compile(r"[^ \t\r\n\f\v]{0,%d}" % _DEST_READ)


def _bad_target(s: str, pos: int) -> bool:
    """Check whether a link target could be unsafe.

    A target is safe only if it is http(s), mailto or a relative path, as a browser would
    read it: escapes and entities decoded, whitespace and controls removed (so
    "&#9;java&#115;cript:" is caught). Only the first _DEST_READ characters are read; a
    target they don't show to be safe counts as unsafe (shown as text, no harm done).

    Args:
        s: The text the target is in.
        pos: Where the target starts in s.

    Returns:
        False only for a target shown to be safe.
    """
    raw = _DEST.match(s, _SPACES.match(s, pos).end()).group()
    dest = html.unescape(_ESCAPE.sub(r"\1", raw))
    dest = "".join(c for c in dest if c > " " and c != "\x7f").lstrip("<").lower()
    if dest.startswith(("http://", "https://", "mailto:")):
        return False
    colon = dest.find(":")
    if colon < 0:
        return len(raw) == _DEST_READ
    return not any(c in "/?#" for c in dest[:colon])   # "a/b:c" is a path; "x:" a scheme


def _inert_line(line: str, next_line: str) -> str:
    """Make one line of Markdown outside code blocks inert (see the note above _inert).

    Args:
        line: The line.
        next_line: The line after it, where a link's target may continue; "" at the end.

    Returns:
        The line with HTML escaped, images turned into links, unsafe link targets broken
        and unpaired backticks escaped. Code spans are kept exactly.
    """
    runs: dict[int, list[int]] = {}
    for m in re.finditer(r"`+", line):
        runs.setdefault(len(m.group()), []).append(m.start())
    pipes = [m.start() for m in re.finditer(r"\|", line)]
    last = len(line.rstrip(" \t"))
    out, p, n = [], 0, len(line)
    while p < n:
        c = line[p]
        if c == "\\" and p + 1 < n and line[p + 1] in _PUNCT:
            out.append(line[p:p + 2])
            p += 2
            continue
        if c == "`":
            q = p
            while q < n and line[q] == "`":
                q += 1
            starts = runs.get(q - p, [])
            k = bisect.bisect_left(starts, q)
            if k < len(starts) and bisect.bisect_left(pipes, q) == bisect.bisect_left(
                    pipes, starts[k]):
                end = starts[k] + q - p
                out.append(line[p:end])
                p = end
            else:
                out.append("\\`" * (q - p))
                p = q
            continue
        if c == "<":
            out.append("&lt;")
        elif c == "&":
            out.append("&amp;")
        elif c == "!" and line.startswith("[", p + 1):
            out.append("\\!")
        elif c == "]" and line.startswith(("(", ":"), p + 1) and (
                _bad_target(line, p + 2) if p + 2 < last else _bad_target(next_line, 0)):
            out.append("]\\" + line[p + 1])     # (the target may be on the next line)
            p += 1
        else:
            out.append(c)
        p += 1
    return "".join(out)


def _inert(text: str) -> str:
    """Make Markdown safe to open in any viewer (see the note above); it looks the same.

    Args:
        text: The Markdown.

    Returns:
        The inert Markdown, with code blocks rewritten with amoeba's own fences.
    """
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        m = _FENCE_LINE.match(lines[i])
        if not m:
            out.append(_inert_line(lines[i], lines[i + 1] if i + 1 < len(lines) else ""))
            i += 1
            continue
        mark, indent = m.group(1), len(lines[i]) - len(lines[i].lstrip(" "))
        lang = _LANG.match(m.group(2).strip())
        code = []
        i += 1
        while i < len(lines):
            line, i = lines[i], i + 1
            closing = line.strip()
            if closing and closing.count(mark[0]) == len(closing) >= len(mark):
                break
            # Remove the opening fence's indentation, as CommonMark does.
            code.append(line[min(indent, len(line) - len(line.lstrip(" "))):])
        fence = _fence("\n".join(code))
        out += [fence + (lang.group() if lang else ""), *code, fence]
    return "\n".join(out)


def chat_ids_or_all(db: DB, ids: list[int] | None) -> list[int]:
    """Use the given chat ids, or every chat's if there are none.

    Args:
        db: The database.
        ids: The chat ids asked for, or None.

    Returns:
        ids if given, otherwise all chat ids, oldest chat first.
    """
    if ids:
        return ids
    return [c["id"] for c in sorted(db.list_chats(), key=lambda c: c["created_at"])]


# One chat per line. "messages" is plain OpenAI chat format (what llama-server, OpenAI, Ollama
# and most tools take): text files as their own text parts, images as data-URL image parts.
# What that format has no room for is in "message_meta", one entry per message in the same
# order: kept apart because some APIs reject unknown fields inside messages. The README
# documents the format.

JSONL_FORMAT = "amoeba-chat/1"
_KEPT_META = ("finish_reason", "interrupted", "usage", "timings")


def _jsonl_message(m, atts) -> tuple[dict, dict]:
    """Turn one stored message into its JSONL form.

    Args:
        m: The message's database row.
        atts: The message's attachment rows.

    Returns:
        The OpenAI-format message and its message_meta entry.
    """
    meta: dict = {"id": m["uuid"], "created_at": _iso(m["created_at"])}
    if m["model"]:
        meta["model"] = m["model"]
    if m["reasoning"]:
        meta["reasoning"] = m["reasoning"]
    extra = load_meta(m)
    meta.update({k: extra[k] for k in _KEPT_META if extra.get(k)})
    if not atts:
        return {"role": m["role"], "content": m["content"]}, meta
    texts, images, described = [], [], []
    for a in atts:
        about = {"kind": a["kind"], "name": a["name"] or "", "mime": a["mime"] or ""}
        if a["kind"] == "image" and a["data"]:
            images.append(({"type": "image_url", "image_url": {"url": data_url(a["mime"], a["data"])}},
                           about))
        elif a["kind"] == "image":
            about["available"] = False
            texts.append(({"type": "text", "text": f"[An image ({a['name']}) was attached here"
                           " but is no longer available]"}, about))
        else:
            texts.append(({"type": "text", "text": render_text(a["name"], a["text"] or "")}, about))
    # Attached text first, then the message, then images: the order the model is sent them.
    parts = [*texts, ({"type": "text", "text": m["content"]}, None), *images]
    for i, (_, about) in enumerate(parts):
        if about is not None:
            described.append({"part": i, **about})
    meta["attachments"] = described
    return {"role": m["role"], "content": [part for part, _ in parts]}, meta


def jsonl_chat(db: DB, chat_id: int) -> dict:
    """Turn a chat into its JSONL record (format amoeba-chat/1).

    Args:
        db: The database.
        chat_id: The chat.

    Returns:
        The record: the chat's details, summary, messages and message_meta.
    """
    chat = db.get_chat(chat_id)
    atts = db.attachments_for_chat(chat_id)
    stored = db.messages(chat_id)
    messages, meta = [], []
    if chat["system_prompt"]:
        messages.append({"role": "system", "content": chat["system_prompt"]})
        meta.append({})
    for m in stored:
        msg, about = _jsonl_message(m, atts.get(m["id"], []))
        messages.append(msg)
        meta.append(about)
    return {
        "format": JSONL_FORMAT,
        "id": chat["uuid"], "title": chat["title"],
        "created_at": _iso(chat["created_at"]), "updated_at": _iso(chat["updated_at"]),
        "summary": chat["summary"],
        "summary_covers_messages": sum(1 for m in stored
                                       if m["id"] <= (chat["summary_upto_id"] or 0)),
        "messages": messages,
        "message_meta": meta,
    }


# Characters some line readers (Python's str.splitlines, for one) treat as line breaks, which
# json.dumps(ensure_ascii=False) leaves as they are: escaped, each chat is exactly one line.
_LINE_BREAKS = {"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}
_LINE_BREAK = re.compile("[\x85\u2028\u2029]")


def jsonl_line(record: dict) -> str:
    """Encode a record as one JSONL line.

    Args:
        record: The record.

    Returns:
        The JSON on one line, ending with a newline.
    """
    text = json.dumps(record, ensure_ascii=False)
    return _LINE_BREAK.sub(lambda m: _LINE_BREAKS[m.group()], text) + "\n"


def export_jsonl(db: DB, ids: list[int], out: Path):
    """Export chats to a JSONL file that only the user can read.

    Args:
        db: The database.
        ids: The chats to export.
        out: The file to write.

    Raises:
        UnsafeTarget: out is a symbolic link.
    """
    with open_private(out) as fp:
        for chat_id in ids:
            fp.write(jsonl_line(jsonl_chat(db, chat_id)))


def _stem(db: DB, chat_id: int) -> str:
    """Make the file name stem for a chat's Markdown export.

    Args:
        db: The database.
        chat_id: The chat.

    Returns:
        The chat number (4 digits) and its title as a slug, e.g. "0007-trip-planning".
    """
    return f"{chat_id:04d}-{_slug(db.get_chat(chat_id)['title'])}"


def output_paths(db: DB, fmt: str, ids: list[int], out: Path) -> list[Path]:
    """List what an export would write over if it is already there.

    Args:
        db: The database.
        fmt: The export format: "jsonl" or "markdown".
        ids: The chats to export.
        out: The output file, or for Markdown the output folder.

    Returns:
        The file, or for Markdown each chat's .md file and image folder.

    Raises:
        UnsafeTarget: The Markdown folder is a symbolic link (files would be written
            wherever it points).
    """
    if fmt != "markdown":
        return [out]
    refuse_link(out)
    return [out / name for i in ids for name in (f"{_stem(db, i)}.md", f"{_stem(db, i)}_files")]


def export_markdown(db: DB, ids: list[int], outdir: Path):
    """Export chats as Markdown files, one per chat, with their images in a folder beside it.

    Args:
        db: The database.
        ids: The chats to export.
        outdir: The folder to write to, created if missing.

    Raises:
        UnsafeTarget: outdir, or a file or folder in it, is a symbolic link.
    """
    # Everything is written through descriptors of folders opened without following links
    # (and refused if they are links), so swapping a folder for a link mid-export can't
    # send files elsewhere.
    refuse_link(outdir)
    outdir.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    out_fd = open_dir(outdir)
    try:
        for chat_id in ids:
            _markdown_chat(db, chat_id, outdir, out_fd)
    finally:
        os.close(out_fd)


def _markdown_chat(db: DB, chat_id: int, outdir: Path, out_fd: int):
    """Write one chat's Markdown file and its images.

    Args:
        db: The database.
        chat_id: The chat.
        outdir: The output folder's path, for naming it in errors.
        out_fd: A descriptor of the output folder; files are written through it.
    """
    chat = db.get_chat(chat_id)
    stem = _stem(db, chat_id)
    atts = db.attachments_for_chat(chat_id)
    files_fd = None
    try:
        lines = [f"# {_md(chat['title']) or 'Untitled'}", "",
                 f"_Created {_iso(chat['created_at']) or '?'} · updated"
                 f" {_iso(chat['updated_at']) or '?'}_", ""]
        if chat["system_prompt"]:
            lines += ["**System prompt:**", "", _inert(chat["system_prompt"]), ""]
        if chat["summary"]:
            lines += ["## Summary of the earlier conversation", "", _inert(chat["summary"]), "",
                      "---", ""]
        for m in db.messages(chat_id):
            label = "User" if m["role"] == "user" else f"Assistant ({_md(m['model']) or 'model'})"
            lines += [f"## {label}", "", f"_{_iso(m['created_at']) or '?'}_", ""]
            for a in atts.get(m["id"], []):
                if a["kind"] == "image" and a["data"]:
                    ext = mimetypes.guess_extension(a["mime"]) or ".bin"
                    rel = Path(f"{stem}_files") / f"{a['id']}{ext}"
                    if files_fd is None:
                        files_fd = open_dir(rel.parent.name, out_fd, outdir / rel.parent)
                    write_private(rel.name, a["data"], files_fd)
                    lines += [f"![{_md(a['name'])}]({rel.as_posix()})", ""]
                elif a["kind"] == "text":
                    fence = _fence(a["text"] or "")
                    lines += [f"<details><summary>Attached: {_html(a['name'])}</summary>", "",
                              fence, a["text"] or "", fence, "", "</details>", ""]
                else:
                    lines += [f"_(attachment {_md(a['name'])} unavailable)_", ""]
            lines += [_inert(m["content"]), ""]
        write_private(f"{stem}.md", "\n".join(lines), out_fd)
    finally:
        if files_fd is not None:
            os.close(files_fd)


def export_memories(db: DB, out: Path):
    """Export every memory to a JSON file that only the user can read.

    Args:
        db: The database.
        out: The file to write.

    Raises:
        UnsafeTarget: out is a symbolic link.
    """
    data = []
    for m in db.memories(all_chats=True):
        chat = db.get_chat(m["chat_id"]) if m["chat_id"] else None
        data.append({
            "id": m["uuid"], "content": m["content"],
            "created_at": int(m["created_at"]), "updated_at": int(m["updated_at"]),
            "chat_id": chat["uuid"] if chat else None, "meta": load_meta(m),
        })
    write_private(out, json.dumps(data, indent=2, ensure_ascii=False))
