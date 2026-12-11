"""Command-line entry point."""

from __future__ import annotations

import argparse
import getpass
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from amoeba import config as config_mod
from amoeba import exporters, openwebui
from amoeba.db import DB
from amoeba.wrap import safe


def _parse_selection(text: str, n: int) -> list[int]:
    text = text.strip().lower()
    if text in ("all", "*"):
        return list(range(n))
    picked = set()
    for part in text.replace(",", " ").split():
        if "-" in part:
            a, _, b = part.partition("-")
            if a.isdigit() and b.isdigit():
                picked.update(range(int(a) - 1, int(b)))
        elif part.isdigit():
            picked.add(int(part) - 1)
    return sorted(i for i in picked if 0 <= i < n)


def _pick_owner(db_path: Path, wanted: str | None):
    """Whose data to import from a webui.db: a stored user id, openwebui.ALL when the
    database has a single owner and --user wasn't given, or None to stop. One webui.db
    holds every Open WebUI account, and importing someone else's memories would put them
    into every chat's prompt, so with several owners amoeba asks (or takes --user)."""
    owners = openwebui.data_owners(db_path)
    if wanted is not None:
        hits = [o for o in owners if openwebui.owner_matches(o, wanted)]
        if len(hits) == 1:
            return hits[0]["id"]
        print(f"--user {safe(wanted)}: "
              + ("several users match" if hits else "no user with chats or memories matches")
              + (" (use the user id)" if hits else ""), file=sys.stderr)
        for o in hits or owners:
            print(f"  {safe(openwebui.owner_label(o))}  id {safe(str(o['id']))}", file=sys.stderr)
        return None
    if len(owners) <= 1:
        return openwebui.ALL
    print(f"This Open WebUI database holds data for {len(owners)} users:")
    for i, o in enumerate(owners, 1):
        print(f"  {i}. {safe(openwebui.owner_label(o))}   "
              f"{o['chats']} chat(s), {o['memories']} memor{'y' if o['memories'] == 1 else 'ies'}")
    try:
        answer = input(f"Import whose data? [1-{len(owners)}, Enter = cancel] ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        answer = ""
    if answer.isdigit() and 1 <= int(answer) <= len(owners):
        return owners[int(answer) - 1]["id"]
    print("nothing imported (--user picks a user without asking)")
    return None


def cmd_import(args, cfg) -> int:
    if args.db:
        db_path = Path(args.db).expanduser()
        data_dir = db_path.parent
    else:
        data_dir = openwebui.find_data_dir()
        db_path = data_dir / "webui.db" if data_dir else None
    uploads = Path(args.uploads).expanduser() if args.uploads else (data_dir / "uploads" if data_dir else None)
    print(f"Open WebUI data dir: {data_dir or 'not found (use --db / --uploads)'}")

    # An export file is one person's chats; the database may hold several people's.
    user = openwebui.ALL
    needs_db = (not args.no_chats and not args.file) or not args.no_memories
    if needs_db and db_path and db_path.exists():
        try:
            user = _pick_owner(db_path, args.user)
        except sqlite3.Error as e:
            print(f"cannot read {safe(str(db_path))}: {safe(str(e))}", file=sys.stderr)
            return 1
        if user is None:
            return 1

    items: list[dict] = []
    if not args.no_chats:
        if args.file:
            items = openwebui.load_export(Path(args.file).expanduser())
        elif db_path and db_path.exists():
            try:
                items = openwebui.load_chats_from_db(db_path, user)
            except sqlite3.Error as e:
                print(f"cannot read {safe(str(db_path))}: {safe(str(e))}", file=sys.stderr)
                return 1
        else:
            print("No export file given and webui.db not found.", file=sys.stderr)
            return 1
        if args.match:
            items = [c for c in items if args.match.lower() in openwebui.chat_title(c).lower()]
        if args.list or args.select:
            for i, c in enumerate(items, 1):
                n = len(openwebui.active_branch(c))
                print(f"{i:>3}. {safe(openwebui.chat_title(c))}  ({n} messages)")
            if args.list:
                return 0
            chosen = _parse_selection(input("Import which chats? (e.g. 1,3-5 or all) "), len(items))
            items = [items[i] for i in chosen]

    # Only the webui.db found automatically is taken to be your own. An export file or a
    # database named with --db may be someone else's: it names chats by id, so it could
    # replace or add a summary to any chat imported earlier, and its memories would go into
    # every chat's prompt. So for those, replacing chats asks first and summaries are never
    # added to existing chats. Memories always come from a database, never from the export
    # file: adding them asks only when that database was named with --db.
    trusted = not args.file and not args.db
    db = DB(cfg.db_path)
    if items and args.update and not trusted:
        replace = openwebui.already_imported(db, items)
        if replace:
            print(f"--update would replace the messages of {len(replace)} existing chat(s):")
            for row, item in replace:
                print(f"  #{row['id']:<4} {safe(row['title'] or '(untitled)')}"
                      f"  <- {safe(openwebui.chat_title(item))}")
            from amoeba.repl import ask_yes
            if not ask_yes("Replace them? [y/N] ", default=False):
                print("nothing imported")
                return 1
    if items:
        stats = openwebui.import_chats(db, items, uploads, update=args.update,
                                       fill_summaries=trusted)
        print(f"chats: {stats['imported']} imported, {stats['updated']} updated, "
              f"{stats['skipped']} already present (use --update to re-import), {stats['empty']} empty"
              + (f", {stats['missing_files']} attachments not found" if stats["missing_files"] else "")
              + (f", {stats['failed']} skipped as unreadable" if stats["failed"] else ""))
        if stats["summaries"]:
            print(f"summaries: {stats['summaries']} Open WebUI compaction summaries imported")
    if not args.no_memories:
        if db_path and db_path.exists():
            try:
                rows = openwebui.load_memories_from_db(db_path, user)
            except sqlite3.Error as e:
                print(f"memories: cannot read {safe(str(db_path))}: {safe(str(e))}", file=sys.stderr)
                return 1
            if args.db:
                new = openwebui.new_memories(db, rows)
                if new:
                    print(f"{safe(str(db_path))} is not the Open WebUI database found"
                          f" automatically. These {len(new)} memories would be added to every"
                          " chat's prompt:")
                    for r in new:
                        print("  - " + " ".join(safe(r["content"]).split())[:200])
                    from amoeba.repl import ask_yes
                    if not ask_yes("Import these memories? [y/N] ", default=False):
                        print("memories: none imported")
                        return 0
            stats = openwebui.import_memories(db, rows)
            print(f"memories: {stats['imported']} imported, {stats['skipped']} already present or deleted")
        else:
            print("memories: skipped (they are not in the export file; pass --db path/to/webui.db)")
    return 0


def cmd_import_chats(args, cfg) -> int:
    """amoeba import chats FILE: amoeba's JSONL, or OpenAI-format chats from other tools."""
    from amoeba import importers
    from amoeba.repl import ask_yes
    path = Path(args.file).expanduser()
    try:
        chats, problems = importers.read_chats(path)
    except (OSError, importers.Unreadable) as e:
        print(f"cannot read {safe(str(path))}: {safe(str(e))}", file=sys.stderr)
        return 1
    for problem in problems[:10]:
        print(f"  ! {safe(problem)}", file=sys.stderr)
    if len(problems) > 10:
        print(f"  ! ... and {len(problems) - 10} more lines skipped", file=sys.stderr)
    if args.match:
        chats = [c for c in chats if args.match.lower() in c.title.lower()]
    if args.list or args.select:
        for i, c in enumerate(chats, 1):
            print(f"{i:>3}. {safe(c.title)}  ({len(c.messages)} messages)")
        if args.list:
            return 0
        chats = [chats[i] for i in _parse_selection(
            input("Import which chats? (e.g. 1,3-5 or all) "), len(chats))]

    db = DB(cfg.db_path)
    # The file names chats by id, so it may name any chat you have (whether or not it came
    # from this file): replacing asks first, listing what would be replaced.
    if args.update:
        replace = importers.already_present(db, chats)
        if replace:
            print(f"--update would replace the messages of {len(replace)} existing chat(s):")
            for row, c in replace:
                print(f"  #{row['id']:<4} {safe(row['title'] or '(untitled)')}"
                      f"  <- {safe(c.title)}")
            if not ask_yes("Replace them? [y/N] ", default=False):
                print("nothing imported")
                return 1
    stats = importers.import_chats(db, chats, update=args.update)
    print(f"chats: {stats['imported']} imported, {stats['updated']} updated, "
          f"{stats['skipped']} already present"
          + ("" if args.update else " (use --update to re-import)")
          + f", {stats['empty']} empty"
          + (f", {len(problems)} lines skipped as unreadable" if problems else ""))
    for note, n in sorted(stats["notes"].items()):
        print(f"  {n} {safe(note)}")
    return 1 if problems and not (stats["imported"] or stats["updated"]) else 0


def cmd_import_memories(args, cfg) -> int:
    """amoeba import memories FILE: lists what would be added and asks. Memories go into
    every chat's prompt (or every prompt of their chat), so a file never adds them unseen."""
    from amoeba import importers
    from amoeba.repl import ask_yes
    path = Path(args.file).expanduser()
    try:
        memories, problems = importers.read_memories(path)
    except (OSError, importers.Unreadable) as e:
        print(f"cannot read {safe(str(path))}: {safe(str(e))}", file=sys.stderr)
        return 1
    for problem in problems[:10]:
        print(f"  ! {safe(problem)}", file=sys.stderr)
    if len(problems) > 10:
        print(f"  ! ... and {len(problems) - 10} more entries skipped", file=sys.stderr)
    db = DB(cfg.db_path)
    new, why = importers.new_memories(db, memories)
    left_out = "".join(f", {n} {reason}" for reason, n in sorted(why.items()))
    if not new:
        print(f"memories: none to import{left_out}")
        return 0
    print(f"These {len(new)} memories would be added:")
    for m in new:
        where = (f"chat #{m['chat_row']['id']} {safe(m['chat_row']['title'] or '(untitled)')}"
                 if m["chat_row"] else "every chat")
        text = " ".join(safe(m["content"]).split())
        long = f"  ({len(m['content']):,} characters)" if len(text) > 200 else ""
        print(f"  - [{where}] {text[:200]}{long}")
    if not ask_yes("Import these memories? [y/N] ", default=False):
        print("memories: none imported")
        return 1
    n = importers.import_memories(db, new)
    print(f"memories: {n} imported{left_out}")
    return 0


def _may_write(paths: list[Path], force: bool) -> bool:
    """Whether an export or backup may go ahead: never through a symbolic link, and only
    replacing existing files after a yes (or with --force)."""
    from amoeba.private import UnsafeTarget, existing
    try:
        if force:
            existing(paths)                   # still refuses links
            return True
        from amoeba.repl import confirm_replace
        if confirm_replace(paths):
            return True
    except UnsafeTarget as e:
        print(f"amoeba: {safe(str(e))}", file=sys.stderr)
        return False
    print("nothing written (--force replaces existing files)", file=sys.stderr)
    return False


def cmd_export(args, cfg) -> int:
    db = DB(cfg.db_path)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    if args.what == "memories":
        if args.to_openwebui:
            # A key typed on the command line ends up in shell history and in `ps`.
            key = os.environ.get("AMOEBA_OPENWEBUI_KEY") or args.key
            if not key and sys.stdin.isatty():
                key = getpass.getpass("Open WebUI API key (Settings > Account): ").strip()
            if not key:
                print("--to-openwebui needs an Open WebUI API key: set AMOEBA_OPENWEBUI_KEY"
                      " (Open WebUI: Settings > Account > API keys)", file=sys.stderr)
                return 1
            # Open WebUI has no per-chat memories: anything sent applies to every chat there,
            # so memories kept to one chat stay behind unless asked for.
            memories = db.memories(all_chats=True)
            chat_only = [m for m in memories if m["chat_id"] is not None]
            if not args.include_chat_memories:
                memories = [m for m in memories if m["chat_id"] is None]
            try:
                stats = openwebui.push_memories(args.to_openwebui, key,
                                                [m["content"] for m in memories])
            except openwebui.PushError as e:
                print(f"amoeba: {safe(str(e))}", file=sys.stderr)
                return 1
            print(f"memories: {stats['added']} added to Open WebUI, {stats['skipped']} already there")
            if chat_only and not args.include_chat_memories:
                print(f"{len(chat_only)} chat-only memories were not sent (Open WebUI would apply"
                      " them to every chat); --include-chat-memories sends them too")
            elif chat_only:
                print(f"(including {len(chat_only)} chat-only memories, which Open WebUI applies"
                      " to every chat)")
            return 0
        out = Path(args.output or f"amoeba-memories-{stamp}.json").expanduser()
        if not _may_write([out], args.force):
            return 1
        exporters.export_memories(db, out)
        print(f"exported {len(db.memories(all_chats=True))} memories to {out.resolve()}")
        return 0

    ids = exporters.chat_ids_or_all(db, args.chat)
    for i in ids:
        if not db.get_chat(i):
            print(f"no chat #{i}", file=sys.stderr)
            return 1
    default = {"openwebui": f"amoeba-openwebui-{stamp}.json",
               "jsonl": f"amoeba-chats-{stamp}.jsonl",
               "markdown": f"amoeba-markdown-{stamp}"}[args.format]
    out = Path(args.output or default).expanduser()
    if not _may_write(exporters.output_paths(db, args.format, ids, out), args.force):
        return 1
    getattr(exporters, f"export_{args.format}")(db, ids, out)
    print(f"exported {len(ids)} chats ({args.format}) to {out.resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="amoeba", description="Minimal terminal chat for llama-server.")
    p.add_argument("--config", help=f"config file (default {config_mod.CONFIG_PATH})")
    sub = p.add_subparsers(dest="cmd", metavar="command")

    s = sub.add_parser("new", help="start a new chat")
    s.add_argument("title", nargs="?", default="")
    s.add_argument("--system", help="system prompt for this chat")

    s = sub.add_parser("open", help="open a chat by number or title")
    s.add_argument("chat")

    s = sub.add_parser("list", help="list chats")
    s.add_argument("-n", type=int, default=30, help="how many (default 30)")

    s = sub.add_parser("search", help="full-text search across all chats")
    s.add_argument("words", nargs="+")

    s = sub.add_parser("import", help="import chats (amoeba JSONL) or Open WebUI data")
    imp = s.add_subparsers(dest="source", metavar="what", required=True)
    c = imp.add_parser("chats", help="chats from a JSONL file: amoeba's own export, or any"
                       " file with one OpenAI-format chat per line")
    c.add_argument("file", help="the .jsonl file")
    c.add_argument("--match", help="only chats whose title contains this text")
    c.add_argument("--select", action="store_true", help="pick chats interactively")
    c.add_argument("--list", action="store_true", help="list chats that would be imported and stop")
    c.add_argument("--update", action="store_true",
                   help="replace chats that are already here (same id) after asking")
    c = imp.add_parser("memories", help="memories from a file `amoeba export memories`"
                       " wrote (lists them and asks first)")
    c.add_argument("file", help="the .json file")
    s = imp.add_parser("openwebui", help="chats and memories from Open WebUI")
    s.add_argument("file", nargs="?", help="export JSON (default: read Open WebUI's webui.db directly)")
    s.add_argument("--db", help="path to Open WebUI's webui.db (auto-detected if omitted; a named database's memories are shown and confirmed before import)")
    s.add_argument("--uploads", help="Open WebUI uploads dir for attachments (auto-detected)")
    s.add_argument("--user", help="whose chats and memories to import when the database holds"
                   " several Open WebUI accounts: email, username or user id (asked otherwise;"
                   " chats in an export file are not filtered)")
    s.add_argument("--match", help="only chats whose title contains this text")
    s.add_argument("--select", action="store_true", help="pick chats interactively")
    s.add_argument("--list", action="store_true", help="list chats that would be imported and stop")
    s.add_argument("--update", action="store_true", help="re-import chats that were imported before (replaces their messages)")
    s.add_argument("--no-memories", action="store_true", help="don't import memories")
    s.add_argument("--no-chats", action="store_true", help="only import memories")

    s = sub.add_parser("export", help="export chats or memories")
    s.add_argument("what", choices=["chats", "memories"])
    s.add_argument("--format", choices=exporters.FORMATS, default="jsonl",
                   help="chats format: jsonl (default; amoeba's own, OpenAI message format,"
                        " reads back with `amoeba import chats`), markdown or openwebui")
    s.add_argument("--chat", type=int, action="append", help="chat number (repeatable; default all)")
    s.add_argument("-o", "--output", help="output file (directory for markdown)")
    s.add_argument("--force", action="store_true",
                   help="replace existing files without asking (symbolic links are still refused)")
    s.add_argument("--to-openwebui", metavar="URL",
                   help="memories: add the global ones to a running Open WebUI")
    s.add_argument("--include-chat-memories", action="store_true",
                   help="with --to-openwebui: also send chat-only memories (Open WebUI has no"
                        " per-chat memories, so they apply to every chat there)")
    s.add_argument("--key", help="Open WebUI API key for --to-openwebui (prefer the"
                   " AMOEBA_OPENWEBUI_KEY variable or the prompt: a key typed here is kept in"
                   " your shell history)")

    s = sub.add_parser("backup", help="copy the database (chats, attachments, memories) to a file")
    s.add_argument("-o", "--output")
    s.add_argument("--force", action="store_true",
                   help="replace existing files without asking (symbolic links are still refused)")

    sub.add_parser("config", help="create the config file if needed and show its path")

    args = p.parse_args(argv)
    cfg = config_mod.load(args.config)

    if args.cmd == "config":
        created = config_mod.write_default(cfg.path)
        print(f"{'created' if created else 'config file:'} {cfg.path}")
        return 0
    if args.cmd == "import":
        return {"chats": cmd_import_chats, "memories": cmd_import_memories}.get(
            args.source, cmd_import)(args, cfg)
    if args.cmd == "export":
        return cmd_export(args, cfg)
    if args.cmd == "backup":
        out = Path(args.output or f"amoeba-backup-{datetime.now():%Y%m%d-%H%M}.db").expanduser()
        if not _may_write([out], args.force):
            return 1
        DB(cfg.db_path).backup(out)
        print(f"backed up to {out.resolve()}")
        return 0

    db = DB(cfg.db_path)
    if args.cmd == "list":
        for c in db.list_chats(args.n):
            print(f"#{c['id']:<4} {datetime.fromtimestamp(c['updated_at']):%Y-%m-%d %H:%M} "
                  f"{c['n']:>4} msgs  {safe(c['title']) or '(untitled)'}")
        return 0
    if args.cmd == "search":
        for r in db.search(" ".join(args.words)):
            print(f"#{r['chat_id']:<4} {safe(r['title'])}: {' '.join(safe(r['snippet']).split())}")
        return 0

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("amoeba's chat mode needs an interactive terminal", file=sys.stderr)
        return 1

    from amoeba.client import Client
    from amoeba.repl import Repl

    if args.cmd == "new":
        chat_id = db.create_chat(args.title, args.system)
    elif args.cmd == "open":
        key = args.chat.lstrip("#")
        chat = db.get_chat(int(key)) if key.isdigit() else None
        if not chat:
            matches = db.find_chats_by_title(args.chat)
            chat = matches[0] if len(matches) == 1 else None
            if len(matches) > 1:
                print("several chats match; use the number:")
                for c in matches:
                    print(f"  #{c['id']:<4} {safe(c['title'])}")
                return 1
        if not chat:
            print(f"no chat matching {args.chat!r}", file=sys.stderr)
            return 1
        chat_id = chat["id"]
    else:
        last = db.get_state("last_chat_id")
        chat = db.get_chat(int(last)) if last and last.isdigit() else None
        chat_id = chat["id"] if chat else db.create_chat()
    db.set_state("last_chat_id", chat_id)

    client = Client(cfg)
    try:
        Repl(cfg, db, client, chat_id).run()
    finally:
        client.close()
        db.close()
    return 0
