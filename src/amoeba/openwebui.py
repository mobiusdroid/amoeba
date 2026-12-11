"""Import from / export to Open WebUI.

Open WebUI stores a chat as a tree (history.messages, linked by parentId/childrenIds)
because regenerating or editing a message creates a branch. We import the branch that
was being viewed (history.currentId walked back to the root) and keep the original JSON
so alternate branches survive an export back to Open WebUI.

Uploaded files are not embedded in the export JSON; they are referenced by id and live
in Open WebUI's data/uploads directory as "<file id>_<filename>".
"""

from __future__ import annotations

import base64
import binascii
import glob
import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path

from amoeba.attachments import MAX_FILE_BYTES, AttachError, data_url, from_bytes, render_text
from amoeba.db import DB, load_meta
from amoeba.wrap import safe

SOURCE = "openwebui"

# The start of a <details> block Open WebUI adds for reasoning and tool calls. Only this
# fixed prefix is matched with a regex; the rest is found with str.find, so cleaning takes
# linear time even on hostile input (a regex for the whole block takes quadratic time
# when opening tags have no closing tag).
_DETAILS_OPEN = re.compile(r'<details\s+type="(?:reasoning|tool_calls|code_interpreter)"')
_SPACE = re.compile(r"\s*")
_DATA_URL_RE = re.compile(r"^data:([^;,]+)?(;base64)?,(.*)$", re.S)


# -- locating Open WebUI's data ------------------------------------------------

def find_data_dir() -> Path | None:
    candidates = []
    if os.environ.get("DATA_DIR"):
        candidates.append(os.environ["DATA_DIR"])
    home = str(Path.home())
    for pattern in (
        f"{home}/.local/share/uv/tools/open-webui/lib/python*/site-packages/open_webui/data",
        f"{home}/.local/share/pipx/venvs/open-webui/lib/python*/site-packages/open_webui/data",
        f"{home}/.local/lib/python*/site-packages/open_webui/data",
        "/usr/local/lib/python*/site-packages/open_webui/data",
        "/app/backend/data",
    ):
        candidates.extend(sorted(glob.glob(pattern), reverse=True))
    for c in candidates:
        if (Path(c) / "webui.db").exists():
            return Path(c)
    return None


def _ro_connect(db_path: Path) -> sqlite3.Connection:
    """Open an Open WebUI database for reading only.

    It may not be the user's own (import --db), so its schema is not trusted: views and
    triggers can't call functions SQLite doesn't mark harmless, and the connection refuses
    writes even if read-only mode were bypassed. The path is percent-encoded into the URI,
    so '?', '#' or '%' in it can't add URI options (like mode=rw)."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        con.execute("PRAGMA trusted_schema = OFF")
        con.execute("PRAGMA query_only = ON")
    except BaseException:
        con.close()
        raise
    con.row_factory = sqlite3.Row
    return con


# -- reading -------------------------------------------------------------------

def _ts(value) -> float | None:
    """Normalise second/millisecond/nanosecond timestamps to seconds. None for anything that
    isn't a positive, finite number (JSON allows 1e400 = infinity, and NaN)."""
    if isinstance(value, bool) or value in (None, ""):
        return None
    try:
        ts = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(ts) or ts <= 0:
        return None
    while ts > 1e11:
        ts /= 1000
    return ts


def _str(value) -> str | None:
    """value if it is a non-empty string, else None (import files can hold any JSON type)."""
    return value if isinstance(value, str) and value else None


def load_export(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError("unrecognised Open WebUI export (expected a list of chats)")
    return [c for c in data if isinstance(c, dict)]


def _json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _messages_from_table(con: sqlite3.Connection, chat_id: str) -> dict:
    """Newer Open WebUI keeps messages in a chat_message table instead of the chat JSON.

    Row ids there are "<chat id>-<message id>"; parent_id and current_message_id use the
    bare message id. Rebuild the history.messages tree that the export format uses.
    SQLite columns can hold any type, so a row without a text id is skipped.
    """
    msgs = {}
    prefix = f"{chat_id}-"
    for r in con.execute("SELECT * FROM chat_message WHERE chat_id = ? ORDER BY created_at", (chat_id,)):
        r = dict(r)
        rid = _str(r.get("id"))
        if rid is None:
            continue
        mid = (rid[len(prefix):] if rid.startswith(prefix) else rid) or rid
        data = _json(r.get("data")) or {}
        msg = dict(data) if isinstance(data, dict) else {}
        content = _json(r.get("content") or "")  # stored JSON-encoded (string or parts list)
        if not isinstance(content, (str, list)):
            content = r.get("content") or ""
        msg.update({
            "id": mid, "parentId": r.get("parent_id"), "role": r.get("role"),
            "content": content,
            "timestamp": r.get("created_at"), "model": r.get("model_id"),
        })
        for key in ("files", "usage", "error", "output", "sources", "meta"):
            value = _json(r.get(key))
            if value:
                msg[key] = value
        if r.get("context_summary"):
            msg["contextSummary"] = r["context_summary"]
        msgs[mid] = msg
    for m in msgs.values():
        m["childrenIds"] = []
    for m in msgs.values():
        if m.get("parentId") in msgs:
            msgs[m["parentId"]]["childrenIds"].append(m["id"])
    return msgs


# -- whose data: one webui.db holds the chats and memories of every Open WebUI account ----

ALL = object()      # load every user's rows (a database with a single owner)


def _has_user_column(con: sqlite3.Connection, table: str) -> bool:
    return con.execute("SELECT 1 FROM pragma_table_info(?) WHERE name = 'user_id'",
                       (table,)).fetchone() is not None


def _rows(con: sqlite3.Connection, table: str, order: str, user) -> list:
    """SELECT * from chat or memory, only `user`'s rows unless user is ALL. A table without
    a user_id column (an old or hand-made database) can't be split by owner and is read
    whole. `IS` matches the stored value exactly, NULL included."""
    sql = f"SELECT * FROM {table}"     # table and order are constants, never input
    if user is not ALL and _has_user_column(con, table):
        return con.execute(f"{sql} WHERE user_id IS ? ORDER BY {order}", (user,)).fetchall()
    return con.execute(f"{sql} ORDER BY {order}").fetchall()


def data_owners(db_path: Path) -> list[dict]:
    """The users who own chats or memories in a webui.db, most data first: dicts with the
    stored user id (any type: the database is read as untrusted), name, email and username
    from the user table (None when unknown), and counts of chats and memories."""
    con = _ro_connect(db_path)
    try:
        owners: dict = {}
        for table, key in (("chat", "chats"), ("memory", "memories")):
            if not con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                               (table,)).fetchone() or not _has_user_column(con, table):
                continue
            for uid, n in con.execute(f"SELECT user_id, count(*) FROM {table} GROUP BY user_id"):
                o = owners.setdefault(uid, {"id": uid, "name": None, "email": None,
                                            "username": None, "chats": 0, "memories": 0})
                o[key] += n
        if owners and con.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'user'").fetchone():
            for r in con.execute('SELECT * FROM "user"'):
                r = dict(r)
                o = owners.get(r.get("id")) if isinstance(r.get("id"), str) else None
                if o:
                    o.update({k: _str(r.get(k)) for k in ("name", "email", "username")})
        return sorted(owners.values(), key=lambda o: (-(o["chats"] + o["memories"]),
                                                      owner_label(o)))
    finally:
        con.close()


def owner_label(o: dict) -> str:
    """"Name <email> (@username)" for a data_owners() entry; not yet made safe to print."""
    parts = [p for p in (o["name"], o["email"] and f"<{o['email']}>",
                         o["username"] and f"(@{o['username']})") if p]
    if parts:
        return " ".join(parts)
    return "(no user)" if o["id"] is None else f"(unknown user {o['id']!r:.60})"


def owner_matches(o: dict, wanted: str) -> bool:
    """--user: the exact user id, or the email or username in any case."""
    w = wanted.strip()
    return (o["id"] == w
            or any(isinstance(o[k], str) and o[k].casefold() == w.casefold()
                   for k in ("email", "username")))


def load_chats_from_db(db_path: Path, user=ALL) -> list[dict]:
    con = _ro_connect(db_path)
    try:
        has_table = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chat_message'"
        ).fetchone()
        out = []
        for r in _rows(con, "chat", "updated_at", user):
            item = dict(r)
            item["chat"] = _json(item.get("chat"))
            if not isinstance(item["chat"], dict):
                continue
            item["meta"] = _json(item.get("meta"))
            history = item["chat"].get("history")
            history = history if isinstance(history, dict) else {}
            # (the database is read as untrusted: any column can hold any type)
            if not history.get("messages") and has_table and _str(item.get("id")):
                item["chat"]["history"] = {
                    "messages": _messages_from_table(con, item["id"]),
                    "currentId": item.get("current_message_id"),
                }
            out.append(item)
        return out
    finally:
        con.close()


def load_memories_from_db(db_path: Path, user=ALL) -> list[dict]:
    con = _ro_connect(db_path)
    try:
        return [dict(r) for r in _rows(con, "memory", "created_at", user)]
    finally:
        con.close()


def chat_body(item: dict) -> dict:
    return item.get("chat") if isinstance(item.get("chat"), dict) else item


def forget_message(raw: str, message_id: str) -> str | None:
    """The stored original JSON of an imported chat (chats.raw) without one message and the
    replies below it, or None if it doesn't contain that message. Deleting a message in
    amoeba must also remove its text from this copy."""
    try:
        item = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(item, dict):
        return None
    body = chat_body(item)
    history = body.get("history") if isinstance(body.get("history"), dict) else {}
    msgs = history.get("messages") if isinstance(history.get("messages"), dict) else {}

    def mid(key, m):
        return m.get("id") if isinstance(m, dict) and isinstance(m.get("id"), str) else key

    by_id = {mid(k, m): k for k, m in msgs.items()}
    flat = body.get("messages") if isinstance(body.get("messages"), list) else []
    if message_id not in by_id and not any(mid(None, m) == message_id for m in flat):
        return None

    # The message and everything below it (replies in other branches hang off it too).
    children: dict = {}
    for k, m in msgs.items():
        if isinstance(m, dict) and isinstance(m.get("parentId"), str):
            children.setdefault(m["parentId"], []).append(mid(k, m))
    gone, todo = set(), [message_id]
    while todo:
        x = todo.pop()
        if x not in gone:
            gone.add(x)
            todo += children.get(x, [])

    parent = msgs.get(by_id.get(message_id), {})
    parent = parent.get("parentId") if isinstance(parent, dict) else None
    parent = parent if isinstance(parent, str) else None
    for x in gone:
        msgs.pop(by_id.get(x), None)
    for m in msgs.values():
        if isinstance(m, dict) and isinstance(m.get("childrenIds"), list):
            m["childrenIds"] = [c for c in m["childrenIds"]
                                if not (isinstance(c, str) and c in gone)]
    if isinstance(history.get("currentId"), str) and history["currentId"] in gone:
        history["currentId"] = parent if parent in by_id and parent not in gone else None
    if flat:
        body["messages"] = [m for m in flat if mid(None, m) not in gone]
    return json.dumps(item)


def chat_title(item: dict) -> str:
    return _str(item.get("title")) or _str(chat_body(item).get("title")) or "Untitled"


def active_branch(item: dict) -> list[dict]:
    chat = chat_body(item)
    history = chat.get("history") if isinstance(chat.get("history"), dict) else {}
    msgs = history.get("messages") if isinstance(history.get("messages"), dict) else {}
    msgs = {k: m for k, m in msgs.items() if isinstance(m, dict)}
    if not msgs:
        flat = chat.get("messages")
        return [m for m in flat if isinstance(m, dict)] if isinstance(flat, list) else []
    current = _str(history.get("currentId")) or _str(item.get("current_message_id"))
    if current not in msgs:
        leaves = [m for m in msgs.values() if not m.get("childrenIds")]
        current = _str(max(leaves or msgs.values(),
                           key=lambda m: _ts(m.get("timestamp")) or 0).get("id"))
    path, seen = [], set()
    while isinstance(current, str) and current in msgs and current not in seen:
        seen.add(current)
        path.append(msgs[current])
        current = msgs[current].get("parentId")
    return path[::-1]


def clean_content(content) -> str:
    if isinstance(content, list):  # OpenAI-style parts
        content = "\n".join(p["text"] for p in content
                            if isinstance(p, dict) and isinstance(p.get("text"), str))
    if not isinstance(content, str):
        return ""
    return _strip_details(content).strip()


def _strip_details(text: str) -> str:
    """Remove <details type="reasoning|tool_calls|code_interpreter" ...>…</details> blocks
    and the whitespace after them."""
    out, pos = [], 0
    while (start := text.find("<details", pos)) >= 0:
        m = _DETAILS_OPEN.match(text, start)
        if not m:
            out.append(text[pos:start + 8])
            pos = start + 8
            continue
        gt = text.find(">", m.end())
        close = text.find("</details>", gt + 1) if gt >= 0 else -1
        if close < 0:
            break       # no complete block here, so none further on either
        out.append(text[pos:start])
        pos = _SPACE.match(text, close + len("</details>")).end()
    out.append(text[pos:])
    return "".join(out)


TOO_LARGE = f"larger than {MAX_FILE_BYTES // (1024 * 1024)} MB"


def _file_bytes(f: dict, uploads: Path | None) -> tuple[str, str | None, bytes | None, str]:
    """(name, mime, data, problem): data is None when the file can't be used, and problem
    says why ("not found", "larger than 50 MB", "unreadable data"). The size limit for
    attachments added by hand applies here too, checked before decoding or reading."""
    inner = f.get("file") if isinstance(f.get("file"), dict) else {}
    meta = inner.get("meta") if isinstance(inner.get("meta"), dict) else {}
    name = _str(f.get("name")) or _str(inner.get("filename")) or _str(meta.get("name")) or "file"
    mime = _str(f.get("content_type")) or _str(meta.get("content_type"))
    url = _str(f.get("url")) or ""
    m = _DATA_URL_RE.match(url)
    if m:
        mime = m.group(1) or mime
        payload = m.group(3)
        if (len(payload) * 3 // 4 if m.group(2) else len(payload)) > MAX_FILE_BYTES:
            return name, mime, None, TOO_LARGE
        try:
            raw = base64.b64decode(payload) if m.group(2) else payload.encode()
        except (binascii.Error, ValueError):
            return name, mime, None, "unreadable data"
        return name, mime, raw, ""
    fid = _str(f.get("id")) or _str(inner.get("id"))
    if not uploads:
        return name, mime, None, "not found"
    candidates = [inner.get("path")]
    if fid:
        candidates.append(str(uploads / f"{fid}_{name}"))
        candidates.extend(glob.glob(str(uploads / f"{glob.escape(str(fid))}_*")))
    root = uploads.resolve()
    for c in candidates:
        # The paths come from the chat data, which may be someone else's export file:
        # read nothing outside the uploads folder (no absolute paths, no "../", no symlinks out).
        if not c or not isinstance(c, str):
            continue
        real = Path(c).resolve()
        if real.is_relative_to(root) and real.is_file():
            if real.stat().st_size > MAX_FILE_BYTES:
                return name, mime, None, TOO_LARGE
            return name, mime, real.read_bytes(), ""
    return name, mime, None, "not found"


# -- importing -----------------------------------------------------------------

def branch_summary(branch: list[dict]) -> tuple[str | None, str | None]:
    """Open WebUI's latest compaction summary on this branch, and the id of the last message
    it covers. A contextSummary stored on message X summarizes the messages before X."""
    for i in range(len(branch) - 1, -1, -1):
        summary = branch[i].get("contextSummary")
        if isinstance(summary, str) and summary.strip():
            return summary.strip(), (branch[i - 1].get("id") if i > 0 else None)
    return None, None


def _apply_summary(db: DB, chat_id: int, summary: str | None, covered_source_id: str | None) -> bool:
    if not summary or not covered_source_id:
        return False
    for m in db.messages(chat_id):
        if load_meta(m).get("source_id") == covered_source_id:
            db.set_summary(chat_id, summary, m["id"])
            return True
    return False


def _prepare_chat(item: dict, branch: list[dict], uploads: Path | None, title: str,
                  log) -> dict:
    """Everything needed to store one chat, read and checked before anything is written,
    so a malformed chat is skipped as a whole (and --update never half-replaces a chat)."""
    chat = chat_body(item)
    params = chat.get("params") if isinstance(chat.get("params"), dict) else {}
    created = _ts(item.get("created_at")) or _ts(chat.get("timestamp")) or time.time()
    messages, missing = [], 0
    for m in branch:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        source_id = _str(m.get("id"))
        meta = {"source_id": source_id}
        for key in ("usage", "error"):
            if m.get(key):
                meta[key] = m[key]
        files = []
        for f in m.get("files") if isinstance(m.get("files"), list) else []:
            if not isinstance(f, dict):
                continue
            name, mime, data, problem = _file_bytes(f, uploads)
            fmeta = {"openwebui_file": {k: v for k, v in f.items() if k != "url" or
                                        not str(v).startswith("data:")}}
            if data is None:
                missing += problem == "not found"
                kind = "image" if (mime or "").startswith("image/") or f.get("type") == "image" else "text"
                files.append(dict(kind=kind, name=name, mime=mime or "", meta=fmeta))
                log(safe(f"  ! {title!r}: attachment {name} {problem}, kept as a placeholder"))
                continue
            try:
                att = from_bytes(name, data, mime)
            except AttachError as e:
                log(safe(f"  ! {title!r}: skipped attachment {name}: {e}"))
                continue
            files.append(dict(kind=att.kind, name=att.name, mime=att.mime, data=att.data,
                              text=att.text, meta=fmeta))
        messages.append(dict(role=role, content=clean_content(m.get("content")),
                             model=_str(m.get("model")), created_at=_ts(m.get("timestamp")),
                             uuid=source_id, meta=meta, files=files))
    return dict(system=_str(chat.get("system")) or _str(params.get("system")),
                created=created, updated=_ts(item.get("updated_at")) or created,
                raw=json.dumps(item), messages=messages, missing=missing)


def already_imported(db: DB, items: list[dict]) -> list[tuple]:
    """(existing chat row, item) for each item matching a chat imported earlier."""
    out = []
    for item in items:
        oid = _str(item.get("id")) or _str(chat_body(item).get("id"))
        row = db.find_chat_by_source(SOURCE, oid) if oid else None
        if row:
            out.append((row, item))
    return out


def import_chats(db: DB, items: list[dict], uploads: Path | None, *, update=False,
                 fill_summaries=True, log=print) -> dict:
    """fill_summaries: add a missing summary to chats imported earlier. Only for data from
    the user's own webui.db: an export file could name one of their chats by its id and
    slip a summary into it (the summary goes into every later prompt of that chat)."""
    stats = {"imported": 0, "updated": 0, "skipped": 0, "empty": 0, "missing_files": 0,
             "summaries": 0, "failed": 0}
    for item in items:
        oid = _str(item.get("id")) or _str(chat_body(item).get("id"))
        title = chat_title(item)
        existing = db.find_chat_by_source(SOURCE, oid) if oid else None
        branch = active_branch(item)
        summary, covered = branch_summary(branch)
        covered = _str(covered)
        if existing and not update:
            stats["skipped"] += 1
            # Older amoeba versions didn't import summaries: fill them in.
            if (fill_summaries and not existing["summary"]
                    and _apply_summary(db, existing["id"], summary, covered)):
                stats["summaries"] += 1
            continue
        if not branch:
            stats["empty"] += 1
            continue
        try:
            chat = _prepare_chat(item, branch, uploads, title, log)
        except Exception as e:  # the file may contain anything: skip this chat, keep going
            stats["failed"] += 1
            log(safe(f"  ! {title!r}: skipped, unreadable chat data ({e.__class__.__name__})"))
            continue

        if existing:
            # Replace the messages but keep the chat itself (its number, chat-only memories).
            chat_id = existing["id"]
            db.delete_messages(chat_id)
            db.update_chat(chat_id, title=title, system_prompt=chat["system"],
                           created_at=chat["created"], updated_at=chat["updated"],
                           raw=chat["raw"], context_start_id=0)
            db.set_summary(chat_id, None, 0)
        else:
            chat_id = db.create_chat(title, chat["system"], uuid=oid, created_at=chat["created"],
                                     updated_at=chat["updated"], source=SOURCE, source_id=oid,
                                     raw=chat["raw"])
        for m in chat["messages"]:
            mid = db.add_message(chat_id, m["role"], m["content"], model=m["model"],
                                 created_at=m["created_at"], uuid=m["uuid"], meta=m["meta"],
                                 touch=False)
            for f in m["files"]:
                db.add_attachment(mid, f.pop("kind"), f.pop("name"), f.pop("mime"), **f)
        stats["missing_files"] += chat["missing"]
        if _apply_summary(db, chat_id, summary, covered):
            stats["summaries"] += 1
        stats["updated" if existing else "imported"] += 1
    return stats


def new_memories(db: DB, rows: list[dict]) -> list[dict]:
    """The memory rows import_memories would add: usable, not imported before, and not
    deleted in amoeba. Each has its "content" stripped."""
    out, seen = [], set()
    for r in rows:
        content = (_str(r.get("content")) or "").strip()
        rid = _str(r.get("id"))
        if (content and rid and rid not in seen and not db.find_memory_by_source(SOURCE, rid)
                and not db.memory_was_deleted(SOURCE, rid)):
            seen.add(rid)
            out.append({**r, "content": content})
    return out


def import_memories(db: DB, rows: list[dict]) -> dict:
    new = new_memories(db, rows)
    stats = {"imported": 0, "skipped": len(rows) - len(new)}
    for r in new:
        content, rid = r["content"], r["id"]
        meta = {k: r.get(k) for k in ("type", "path") if r.get(k)}
        db.add_memory(content, uuid=rid, created_at=_ts(r.get("created_at")),
                      updated_at=_ts(r.get("updated_at")), source=SOURCE, source_id=rid,
                      meta=meta)
        stats["imported"] += 1
    return stats


# -- exporting -----------------------------------------------------------------

def _export_files(attachments) -> tuple[list[dict], list[str]]:
    """Returns (Open WebUI file entries, text blocks to inline into the message)."""
    files, inline = [], []
    for a in attachments:
        original = load_meta(a).get("openwebui_file")
        if a["kind"] == "image" and a["data"]:
            files.append({"type": "image", "url": data_url(a["mime"], a["data"]),
                          "name": a["name"]})
        elif original:
            files.append(original)
        elif a["kind"] == "text":
            inline.append(render_text(a["name"], a["text"] or ""))
    return files, inline


def export_chat(db: DB, chat_id: int) -> dict:
    chat = db.get_chat(chat_id)
    raw = json.loads(chat["raw"]) if chat["raw"] else {}
    raw_body = chat_body(raw) if raw else {}
    raw_msgs = dict((raw_body.get("history") or {}).get("messages") or {})
    original_path = {m.get("id") for m in active_branch(raw)} if raw else set()

    attachments = db.attachments_for_chat(chat_id)
    ours, models = [], []
    prev_id = None
    for m in db.messages(chat_id):
        meta = load_meta(m)
        mid = meta.get("source_id") or m["uuid"]
        files, inline = _export_files(attachments.get(m["id"], []))
        content = "\n\n".join(inline + [m["content"]]) if inline else m["content"]
        msg = dict(raw_msgs.get(mid) or {})
        # The original summary may have been cleared or replaced in amoeba; only amoeba's
        # current one (added below) is exported.
        msg.pop("contextSummary", None)
        msg.update({"id": mid, "parentId": prev_id, "childrenIds": [], "role": m["role"],
                    "content": content, "timestamp": int(m["created_at"])})
        if files:
            msg["files"] = files
        if m["role"] == "assistant":
            model = m["model"] or msg.get("model") or "llama-server"
            msg["model"] = model
            msg.setdefault("done", True)
            if model not in models:
                models.append(model)
        msg["_db_id"] = m["id"]
        ours.append(msg)
        prev_id = mid

    # Our summary goes where Open WebUI keeps its compaction summary: on the first message
    # after the ones it covers (or the last message, if it covers everything).
    if chat["summary"] and ours:
        target = next((x for x in ours if x["_db_id"] > chat["summary_upto_id"]), ours[-1])
        target["contextSummary"] = chat["summary"]
    for x in ours:
        x.pop("_db_id", None)

    # Keep alternate branches from the original Open WebUI chat whose ancestors still exist.
    tree = {m["id"]: m for m in ours}
    extras = {k: dict(v) for k, v in raw_msgs.items() if k not in tree and k not in original_path}
    changed = True
    while changed:
        changed = False
        for k, v in list(extras.items()):
            if v.get("parentId") is None or v["parentId"] in tree:
                tree[k] = v
                del extras[k]
                changed = True
    for v in tree.values():
        v["childrenIds"] = []
    for v in tree.values():
        parent = v.get("parentId")
        if parent in tree:
            tree[parent]["childrenIds"].append(v["id"])

    created = int(chat["created_at"])
    body = dict(raw_body)
    body.update({
        "title": chat["title"] or "Untitled",
        "models": models or raw_body.get("models") or ["llama-server"],
        "history": {"messages": tree, "currentId": prev_id},
        "messages": ours,
        "timestamp": raw_body.get("timestamp") or created * 1000,
    })
    # The system prompt is amoeba's current one: an original that was cleared or changed
    # must not come back, and Open WebUI also reads it from params.
    params = dict(body["params"]) if isinstance(body.get("params"), dict) else {}
    body.pop("system", None)
    params.pop("system", None)
    if chat["system_prompt"]:
        body["system"] = params["system"] = chat["system_prompt"]
    if params or "params" in body:
        body["params"] = params
    item = dict(raw)
    item.update({
        "id": chat["uuid"],
        "title": chat["title"] or "Untitled",
        "chat": body,
        "created_at": created,
        "updated_at": int(chat["updated_at"]),
        "current_message_id": prev_id,
    })
    for k, v in (("user_id", ""), ("share_id", None), ("archived", False), ("pinned", False),
                 ("meta", {}), ("folder_id", None)):
        item.setdefault(k, v)
    return item


class PushError(Exception):
    pass


def push_memories(url: str, key: str, contents: list[str], log=print) -> dict:
    """Add memories to a running Open WebUI via its API, skipping exact duplicates.
    Raises PushError (with the count added so far) on any failure."""
    import httpx

    from amoeba.client import MAX_JSON, TooLarge, http_client, read_body
    stats = {"added": 0, "skipped": 0}
    url = url.rstrip("/")

    def failed(what: str) -> PushError:
        done = f" ({stats['added']} memories were added before this)" if stats["added"] else ""
        return PushError(what + done)

    with http_client(url, key, timeout=30) as http:
        try:
            # Read with a size limit: the URL may not be Open WebUI at all.
            with http.stream("GET", "/api/v1/memories/") as r:
                r.raise_for_status()
                data = json.loads(read_body(r, MAX_JSON, f"the answer from {url}"))
        except TooLarge as e:
            raise failed(str(e)) from None
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            hint = ": check the API key" if code in (401, 403) else ""
            raise failed(f"Open WebUI returned HTTP {code}{hint}") from None
        except httpx.HTTPError as e:
            raise failed(f"cannot reach {url} ({e.__class__.__name__})") from None
        except ValueError:
            raise failed(f"{url} did not return JSON; is it Open WebUI?") from None
        if not isinstance(data, list):
            raise failed(f"unexpected response from {url}; is it Open WebUI?")
        existing = {m["content"].strip() for m in data
                    if isinstance(m, dict) and isinstance(m.get("content"), str)}
        for content in contents:
            if content.strip() in existing:
                stats["skipped"] += 1
                continue
            try:
                # Only the status matters: the body is never read, however large.
                with http.stream("POST", "/api/v1/memories/add", json={"content": content}) as r:
                    r.raise_for_status()
            except httpx.HTTPStatusError as e:
                raise failed(f"Open WebUI returned HTTP {e.response.status_code}"
                             " while adding a memory") from None
            except httpx.HTTPError as e:
                raise failed(f"lost the connection to {url} ({e.__class__.__name__})") from None
            existing.add(content.strip())
            stats["added"] += 1
    return stats
