"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from amoeba import config as config_mod
from amoeba import exporters
from amoeba.db import DB
from amoeba.wrap import safe, when


def _parse_selection(text: str, n: int) -> list[int]:
    """Turn a typed selection like "1,3-5" or "all" into list indexes.

    Args:
        text: The selection: numbers and ranges separated by commas or spaces, or "all"
            or "*". Parts that aren't numbers or ranges are ignored.
        n: How many items there are to pick from.

    Returns:
        The 0-based indexes picked, sorted, without duplicates or indexes out of range.
    """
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


def cmd_import_chats(args, cfg) -> int:
    """Run `amoeba import chats FILE`: amoeba's JSONL, or OpenAI-format chats.

    Args:
        args: The parsed command line: file, match, list, select and update.
        cfg: The loaded config.

    Returns:
        The exit status: 1 if the file can't be read, the user declines replacing chats, or
        every line was unreadable and nothing was imported; otherwise 0.
    """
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
            print(f"--update would replace {len(replace)} existing chat(s) with the file's"
                  " version (messages, title, system prompt and summary):")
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
    """Run `amoeba import memories FILE`: list what would be added and ask first.

    Memories go into every chat's prompt (or every prompt of their chat), so a file never
    adds them unseen.

    Args:
        args: The parsed command line: file.
        cfg: The loaded config.

    Returns:
        The exit status: 1 if the file can't be read or the user declines; otherwise 0.
    """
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
    """Decide whether an export or backup may go ahead.

    It never writes through a symbolic link, and only replaces existing files after a yes
    (or with --force). Why it may not is printed to stderr.

    Args:
        paths: The files the export or backup would write.
        force: Whether --force was given.

    Returns:
        True if it may write.
    """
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
    """Run `amoeba export chats|memories`.

    Args:
        args: The parsed command line: what, format, chat, output and force.
        cfg: The loaded config.

    Returns:
        The exit status: 1 if a chat doesn't exist or the files may not be written;
        otherwise 0.
    """
    db = DB(cfg.db_path)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    if args.what == "memories":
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
    default = {"jsonl": f"amoeba-chats-{stamp}.jsonl",
               "markdown": f"amoeba-markdown-{stamp}"}[args.format]
    out = Path(args.output or default).expanduser()
    if not _may_write(exporters.output_paths(db, args.format, ids, out), args.force):
        return 1
    getattr(exporters, f"export_{args.format}")(db, ids, out)
    print(f"exported {len(ids)} chats ({args.format}) to {out.resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the command, or start a chat.

    Args:
        argv: The arguments, without the program name; sys.argv[1:] if None.

    Returns:
        The exit status.
    """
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

    s = sub.add_parser("import", help="import chats or memories that amoeba exported")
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

    s = sub.add_parser("export", help="export chats or memories")
    s.add_argument("what", choices=["chats", "memories"])
    s.add_argument("--format", choices=exporters.FORMATS, default="jsonl",
                   help="chats format: jsonl (default; amoeba's own, OpenAI message format,"
                        " reads back with `amoeba import chats`) or markdown")
    s.add_argument("--chat", type=int, action="append", help="chat number (repeatable; default all)")
    s.add_argument("-o", "--output", help="output file (directory for markdown)")
    s.add_argument("--force", action="store_true",
                   help="replace existing files without asking (symbolic links are still refused)")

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
        return {"chats": cmd_import_chats, "memories": cmd_import_memories}[args.source](args, cfg)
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
            print(f"#{c['id']:<4} {when(c['updated_at']):<16} "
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

    chat_id, title, system = None, "", None
    if args.cmd == "new":
        title, system = args.title, args.system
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

    client = Client(cfg)
    try:
        Repl(cfg, db, client, chat_id, title=title, system_prompt=system).run()
    finally:
        client.close()
        db.close()
    return 0
