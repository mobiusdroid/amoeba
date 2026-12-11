"""Exports: Open WebUI JSON, generic JSONL (OpenAI message format), Markdown, memories."""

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

from amoeba import openwebui
from amoeba.context import message_payload
from amoeba.db import DB, load_meta
from amoeba.private import open_dir, open_private, refuse_link, write_private

FORMATS = ("openwebui", "jsonl", "markdown")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()[:50] or "chat"


# Everything in a Markdown export can come from someone else: an imported chat, or a model
# reply steered by an attached file. Viewers that render HTML would run "<img src=x
# onerror=...>" as written, and any viewer loads a Markdown image as soon as the file is
# opened, which can send text to another site in its URL.
#
# - Titles, model names and attachment names are one line of plain text (_md, _html).
# - Message text, system prompts and summaries stay Markdown, made inert by _inert().

def _md(text) -> str:
    """One line of plain text for Markdown: no HTML, no links/images/emphasis/code."""
    text = " ".join(str(text or "").split())
    return html.escape(re.sub(r"([\\`*_\[\]])", r"\\\1", text))


def _html(text) -> str:
    """One line of plain text inside an HTML tag (Markdown isn't processed there)."""
    return html.escape(" ".join(str(text or "").split()))


def _fence(text: str) -> str:
    """A code fence the text can't close: longer than any run of backticks in it."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


# -- inert Markdown ------------------------------------------------------------------------
#
# The guarantee: every '<' is escaped unless it is inside a code block or code span that
# any CommonMark viewer will also see as code. Where amoeba and a viewer could disagree, the
# result is only cosmetic (a visible "&lt;" or "\`"), never live HTML:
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
_DEST_READ = 200          # characters of a link target read to judge it
_DEST = re.compile(r"[^ \t\r\n\f\v]{0,%d}" % _DEST_READ)


def _bad_target(s: str, pos: int) -> bool:
    """False only for a link target at s[pos:] that is http(s), mailto or a relative path, as
    a browser would read it: escapes and entities decoded, whitespace and controls removed
    (so "&#9;java&#115;cript:" is caught). Only the first _DEST_READ characters are read;
    a target they don't show to be safe counts as unsafe (shown as text, no harm done)."""
    raw = _DEST.match(s, _SPACES.match(s, pos).end()).group()
    dest = html.unescape(_ESCAPE.sub(r"\1", raw))
    dest = "".join(c for c in dest if c > " " and c != "\x7f").lstrip("<").lower()
    if dest.startswith(("http://", "https://", "mailto:")):
        return False
    colon = dest.find(":")
    if colon < 0:                              # no scheme, if the whole target was read
        return len(raw) == _DEST_READ
    return not any(c in "/?#" for c in dest[:colon])   # "a/b:c" is a path; "x:" a scheme


def _inert_line(line: str, next_line: str) -> str:
    runs: dict[int, list[int]] = {}             # backtick run length -> start positions
    for m in re.finditer(r"`+", line):
        runs.setdefault(len(m.group()), []).append(m.start())
    pipes = [m.start() for m in re.finditer(r"\|", line)]
    last = len(line.rstrip(" \t"))             # past it, the rest of the line is blank
    out, p, n = [], 0, len(line)
    while p < n:
        c = line[p]
        if c == "\\" and p + 1 < n and line[p + 1] in _PUNCT:
            out.append(line[p:p + 2])           # a backslash escape, kept as it is
            p += 2
            continue
        if c == "`":
            q = p
            while q < n and line[q] == "`":
                q += 1
            starts = runs.get(q - p, [])
            k = bisect.bisect_left(starts, q)   # the closing run: the next one this long
            if k < len(starts) and bisect.bisect_left(pipes, q) == bisect.bisect_left(
                    pipes, starts[k]):          # (no '|' in between)
                end = starts[k] + q - p
                out.append(line[p:end])         # a code span: kept exactly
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
    """Markdown made safe to open in any viewer (see above); it looks the same."""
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


def _stem(db: DB, chat_id: int) -> str:
    return f"{chat_id:04d}-{_slug(db.get_chat(chat_id)['title'])}"


def output_paths(db: DB, fmt: str, ids: list[int], out: Path) -> list[Path]:
    """What an export would write over if it is already there: the file, or for Markdown
    each chat's .md file and image folder. Raises UnsafeTarget if the Markdown folder is a
    symbolic link (files would be written wherever it points)."""
    if fmt != "markdown":
        return [out]
    refuse_link(out)
    return [out / name for i in ids for name in (f"{_stem(db, i)}.md", f"{_stem(db, i)}_files")]


def export_markdown(db: DB, ids: list[int], outdir: Path):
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
    chat = db.get_chat(chat_id)
    stem = _stem(db, chat_id)
    atts = db.attachments_for_chat(chat_id)
    files_fd = None
    try:
        lines = [f"# {_md(chat['title']) or 'Untitled'}", "",
                 f"_Created {_iso(chat['created_at'])} · updated {_iso(chat['updated_at'])}_", ""]
        if chat["system_prompt"]:
            lines += ["**System prompt:**", "", _inert(chat["system_prompt"]), ""]
        if chat["summary"]:
            lines += ["## Summary of the earlier conversation", "", _inert(chat["summary"]), "",
                      "---", ""]
        for m in db.messages(chat_id):
            label = "User" if m["role"] == "user" else f"Assistant ({_md(m['model']) or 'model'})"
            lines += [f"## {label}", "", f"_{_iso(m['created_at'])}_", ""]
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
    data = []
    for m in db.memories(all_chats=True):
        chat = db.get_chat(m["chat_id"]) if m["chat_id"] else None
        data.append({
            "id": m["uuid"], "content": m["content"],
            "created_at": int(m["created_at"]), "updated_at": int(m["updated_at"]),
            "chat_id": chat["uuid"] if chat else None, "meta": load_meta(m),
        })
    write_private(out, json.dumps(data, indent=2, ensure_ascii=False))
