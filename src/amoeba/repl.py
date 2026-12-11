"""The interactive chat loop and its /commands."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from prompt_toolkit import PromptSession
from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.history import History
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from amoeba import attachments as att
from amoeba import compaction, exporters
from amoeba.markdown import Renderer, render
from amoeba.wrap import WordWrapProcessor, Wrapper, safe, when as _when, wrap
from amoeba.attachments import AttachError, Attachment
from amoeba.client import Client, ServerError
from amoeba.config import Config
from amoeba.context import Estimator, build, merge_same_role, system_text
from amoeba.db import DB
from amoeba.private import existing

TTY = sys.stdout.isatty()


def _style(code: str):
    return lambda s: f"\x1b[{code}m{s}\x1b[0m" if TTY else s


dim, bold, red, cyan, green, yellow = (_style(c) for c in ("2", "1", "31", "36", "32", "33"))

AMOEBA_ART = (
    "  .~~~-.",
    " ( ● ° `~.",
    "  `~-.__.'",
)

HELP = """\
Typing
  Enter                      send
  Alt+Enter (or Esc, Enter)  new line
  Up / Down                  earlier inputs in this chat (last 1000 kept;
                             deleted with the chat)
  @path/to/file              attach a file inline (if it exists; ~ works);
                             lists the full paths and sends only after y
                             (Enter keeps the message in the prompt)
  //text                     send a message starting with '/'
  Ctrl+C                     stop a reply, clear the line, or cancel a
                             compaction you are waiting for
  Ctrl+D                     quit (on an empty line)
  Pasting multi-line text is safe: it is inserted, not sent.

Chats
  /new [title]               start a new chat (saved when you send its first
                             message; amoeba also starts on a new chat)
  /list [n], /ls [n]         recent chats (default 20)
  /open <id|title>           switch chat (no argument: list chats)
  /rename <title>            rename this chat
  /title [text]              let the model title it, or set it to text
  /delete [id|title]         delete a chat after asking (default: this one)
  /search <words>            find messages with all the words, in all chats
                             (top 20)
  /history [n]               show the last n messages (default 10)
  /system                    show the system prompt
  /system <text>             set this chat's system prompt
  /system -                  use the config's default system prompt
  /system none               no system prompt

Messages
  /edit [text]               compose in your editor (starting from text)
  /retry                     regenerate the last reply
  /undo                      undo the last exchange; your text and
                             attachments go back to the prompt

Attachments (sent with your next message)
  /file <path>...            text, code or PDF files
  /image [path]...           image files; no path: image from the clipboard
  /pending                   list pending attachments
  /drop                      discard all pending attachments
  Quote paths that contain spaces. Clipboard images need wl-paste
  (Wayland) or xclip (X11).

Long chats (older messages become a summary once the context is ~85% full)
  /compact                   summarize now
  /summary                   show the summary
  /summary edit              correct the summary in your editor
  /summary clear             remove it (rewritten at the next compaction)
  /review                    approve memories suggested by compaction

Memories (included in every chat)
  /remember <text>           save a memory
  /remember -c <text>        save a memory for this chat only (once the
                             chat is saved)
  /memories                  list (all-chat ones and this chat's)
  /memories edit             add, change or delete them in your editor
  /forget <id>...            delete by number, e.g. /forget 3 7 or #3,#7
  /distill                   model suggests memories, you approve

Other
  /context                   context usage
  /context reset             send the full history again
  /export [fmt] [path]       export this chat: markdown (default) or jsonl
                             (amoeba's own format; amoeba import chats reads
                             it back). Markdown goes into a folder, jsonl
                             into a file; default: chat-N-markdown/ or
                             chat-N.jsonl here.
                             Asks before replacing files; never writes
                             through a symbolic link
  /info                      server and storage info
  /help, /h, /?              this list
  /quit, /q, /exit           quit (plain 'quit' or 'exit' also works)

Outside the chat
  amoeba --help              import, export, backup, config and more
"""

DISTILL_PROMPT = (
    "Look back over our conversation and list NEW facts about me that would be useful to "
    "remember in future conversations: lasting preferences, background, ongoing projects, goals. "
    "Do not repeat anything you were already told to remember. Skip temporary details and "
    "general knowledge. Write each fact as a short, self-contained sentence on its own line "
    'starting with "- ". If there is nothing worth remembering, reply with exactly: NONE'
)

TITLE_PROMPT = (
    "Reply with only a short title (3 to 6 words) for this conversation so far. "
    "No quotes, no trailing punctuation."
)


class Quit(Exception):
    pass


@dataclass
class StreamResult:
    text: str = ""
    reasoning: str = ""
    info: dict = field(default_factory=dict)
    interrupted: bool = False
    error: str | None = None


class Status:
    """A transient one-line status (e.g. prompt progress) that disappears on output."""

    def __init__(self):
        self.shown = False

    def show(self, msg: str):
        if TTY:
            sys.stdout.write("\r\x1b[K" + dim(msg))
            sys.stdout.flush()
            self.shown = True

    def clear(self):
        if self.shown:
            sys.stdout.write("\r\x1b[K")
            sys.stdout.flush()
            self.shown = False


def collect_inline(text: str) -> tuple[str, list[tuple[Path, Attachment]], list[str]]:
    """Find @path references to existing files. Returns the text with each attached
    @path replaced by the file name, the (full path, attachment) pairs, and errors."""
    found: list[tuple[Path, Attachment]] = []
    errors: list[str] = []

    def attach(match):
        path = match.group(1)
        full = Path(os.path.expanduser(path))
        if not full.is_file():
            return match.group(0)
        try:
            found.append((full.resolve(), att.from_path(path)))
            return full.name
        except AttachError as e:
            errors.append(str(e))
            return match.group(0)

    return re.sub(r"(?<!\S)@(\S+)", attach, text), found, errors


def ask_yes(question: str, default: bool = True) -> bool:
    """A y/n question; Enter gives the default, Ctrl+C or Ctrl+D mean no."""
    try:
        answer = input(question).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes") or (default and not answer)


def confirm_replace(paths: list[Path]) -> bool:
    """Ask before an export or backup replaces files that are already there (a typo or a
    pasted "/export jsonl ~/.bashrc" would otherwise destroy them). True when nothing is
    there or the answer is yes; Enter and no terminal mean no."""
    there = existing(paths)
    if not there:
        return True
    if len(there) == 1:
        return ask_yes(f"{safe(str(there[0]))} already exists. Replace it? [y/N] ", default=False)
    print(f"{len(there)} of the files already exist:")
    for p in there[:5]:
        print(f"  {safe(str(p))}")
    if len(there) > 5:
        print(f"  ... and {len(there) - 5} more")
    return ask_yes("Replace them? [y/N] ", default=False)


HISTORY_KEEP = 1000     # Up-arrow entries kept per chat


class ChatHistory(History):
    """Up-arrow history of the current chat, kept in the database: deleting a chat deletes
    what was typed in it, and deleting a message (/undo) deletes the input that sent it.
    With input_history = false it is kept in memory for this session only.

    A new chat that isn't saved yet (chat_id None) keeps its inputs in memory; save()
    stores them once the chat is saved, and they are gone if it never is.

    prompt_toolkit reloads the history at every prompt, so switch() takes effect at the
    next one."""

    def __init__(self, db: DB, chat_id: int | None, keep: bool = True):
        super().__init__()
        self.db, self.chat_id, self.keep = db, chat_id, keep
        self.session_only: dict[int, list[str]] = {}    # keep=False: chat id -> inputs
        self.unsaved: list[str] = []                    # typed in the chat not saved yet
        self.last: tuple[int, str] | None = None        # (id, text) of the latest stored input

    def switch(self, chat_id: int | None):
        self.chat_id = chat_id
        self.unsaved = []
        self.reload()

    def save(self, chat_id: int):
        """The new chat was just saved as chat_id: keep what was typed in it."""
        entries, self.unsaved, self.chat_id = self.unsaved, [], chat_id
        if not self.keep:
            self.session_only[chat_id] = entries
            return
        for string in entries:
            self.last = (self.db.add_input(chat_id, string), string)
        self.db.trim_inputs(chat_id, HISTORY_KEEP)

    def reload(self):
        """Read the history again at the next prompt (after something was deleted)."""
        self._loaded, self._loaded_strings, self.last = False, [], None

    def load_history_strings(self):
        if self.chat_id is None:
            return self.unsaved[::-1]
        if self.keep:
            return self.db.inputs(self.chat_id)
        return self.session_only.get(self.chat_id, [])[::-1]

    def store_string(self, string: str):
        if self.chat_id is None:
            self.unsaved.append(string)
            del self.unsaved[:-HISTORY_KEEP]
            return
        if not self.keep:
            entries = self.session_only.setdefault(self.chat_id, [])
            entries.append(string)
            del entries[:-HISTORY_KEEP]
            return
        self.last = (self.db.add_input(self.chat_id, string), string)
        self.db.trim_inputs(self.chat_id, HISTORY_KEEP)

    def link(self, typed: str, message_id: int):
        """Tie the latest input to the message it sent, if `typed` is that input."""
        if self.last and self.last[1].rstrip() == typed:
            self.db.link_input(self.last[0], message_id)
            self.last = None


def chat_history(cfg: Config, db: DB, chat_id: int | None) -> ChatHistory:
    """With input_history = false, inputs stored by earlier sessions are deleted."""
    if not cfg.input_history:
        db.delete_inputs()
    return ChatHistory(db, chat_id, keep=cfg.input_history)


def _one_line(text: str, width: int = 70) -> str:
    text = " ".join(safe(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


class Repl:
    def __init__(self, cfg: Config, db: DB, client: Client, chat_id: int | None,
                 title: str = "", system_prompt: str | None = None):
        """chat_id None: a new chat, saved (with this title and system prompt) when the
        first message is sent."""
        self.cfg, self.db, self.client = cfg, db, client
        self.chat_id = chat_id
        self.draft = {"title": title, "system_prompt": system_prompt}
        self.est = Estimator()
        self.markdown = cfg.render_markdown and TTY
        self.pending: list[Attachment] = []
        self.next_default = ""

        kb = KeyBindings()

        @kb.add("enter")
        def _submit(event):
            event.current_buffer.validate_and_handle()

        @kb.add("escape", "enter")
        def _newline(event):
            event.current_buffer.insert_text("\n")

        self.history = chat_history(cfg, db, chat_id)
        self.session = PromptSession(
            history=self.history,
            key_bindings=kb,
            multiline=True,
            # Every line of your input starts with a cyan bar.
            prompt_continuation=lambda width, line, soft: [("class:arrow", "▌"),
                                                           ("", " " * (width - 1))],
            # Words that don't fit at the end of a row move to the next row whole.
            input_processors=[WordWrapProcessor(
                lambda: get_cwidth("".join(t for _, t, *_ in self.prompt_message())))],
            refresh_interval=0.5,   # keeps the background-compaction indicator current
            # A bold cyan arrow (like the "you" label in /history) marks your messages;
            # the text itself stays in the normal colour.
            style=Style.from_dict({"arrow": "ansicyan bold",
                                   "tags": "ansibrightblack"}),
        )
        self.bg: dict | None = None   # background compaction: thread, cancel, status, result
        self.suggestion_count = len(db.suggestions())
        self.commands = {
            "help": self.cmd_help, "h": self.cmd_help, "?": self.cmd_help,
            "new": self.cmd_new, "list": self.cmd_list, "ls": self.cmd_list,
            "open": self.cmd_open, "rename": self.cmd_rename, "title": self.cmd_title,
            "delete": self.cmd_delete, "search": self.cmd_search, "history": self.cmd_history,
            "system": self.cmd_system, "edit": self.cmd_edit, "retry": self.cmd_retry,
            "undo": self.cmd_undo, "file": self.cmd_file, "image": self.cmd_image,
            "pending": self.cmd_pending, "drop": self.cmd_drop,
            "remember": self.cmd_remember, "memories": self.cmd_memories,
            "forget": self.cmd_forget, "distill": self.cmd_distill,
            "compact": self.cmd_compact, "summary": self.cmd_summary, "review": self.cmd_review,
            "context": self.cmd_context, "export": self.cmd_export, "info": self.cmd_info,
            "quit": self.cmd_quit, "exit": self.cmd_quit, "q": self.cmd_quit,
        }

    # -- main loop ---------------------------------------------------------
    def run(self):
        self.banner()
        while True:
            try:
                text = self.session.prompt(self.prompt_message, default=self.next_default)
            except KeyboardInterrupt:
                self.next_default = ""
                continue
            except EOFError:
                break
            self.next_default = ""
            self.report_background()
            stripped = text.strip()
            if not stripped and not self.pending:
                continue
            if stripped.lower() in ("exit", "quit") and not self.pending:
                break
            print()   # one blank line between the prompt and the response, and after it
            command = stripped.startswith("/") and not stripped.startswith("//")
            saved = None if command else self.db.message_count(self.chat_id)
            try:
                if command:
                    self.dispatch(stripped)
                else:
                    self.send(stripped[1:] if stripped.startswith("//") else text.rstrip(),
                              typed=text.rstrip())
            except Quit:
                break
            except KeyboardInterrupt:
                print()
            except Exception as e:
                # A failing command (an unclosed quote in /file, /export to a folder you
                # can't write to, ...) must not end the session; everything is saved already.
                self.report_error(e, stripped.split()[0] if command else None,
                                  unsaved=saved is not None
                                  and self.db.message_count(self.chat_id) == saved,
                                  typed=text.rstrip())
            print()
        if self.bg and self.bg["thread"].is_alive():
            self.bg["cancel"].set()
            self.bg["thread"].join(timeout=5)

    def report_error(self, e: Exception, command: str | None, unsaved: bool, typed: str):
        what = f"{safe(command)} failed" if command else "sending failed"
        detail = str(e) or e.__class__.__name__
        print(red(f"! {what}: {safe(detail)}"))
        if unsaved:
            self.next_default = typed
            print(dim("your message wasn't sent; it is back in the prompt"))
        elif command is None:
            print(dim("your message is saved; /retry to try again"))

    def prompt_message(self) -> FormattedText:
        tags = []
        if self.bg:
            tags.append(self.bg["status"] if self.bg["thread"].is_alive() else "compaction finished")
        if self.suggestion_count:
            tags.append(f"{self.suggestion_count} memory suggestion{'s' * (self.suggestion_count > 1)}: /review")
        if self.pending:
            tags.append(f"{len(self.pending)} attached")
        return FormattedText([("class:arrow", "▌ "), ("class:tags", "".join(f"[{t}] " for t in tags)),
                              ("class:arrow", "› ")])

    # Commands that only read and can run while a compaction works in the background.
    SAFE_DURING_BACKGROUND = {"help", "h", "?", "list", "ls", "search", "history", "memories",
                              "pending", "drop", "file", "image", "info", "review", "remember",
                              "forget"}

    def dispatch(self, line: str):
        m = re.match(r"/(\S+)\s*(.*)", line, re.S)
        name, arg = m.group(1).lower(), m.group(2).strip()
        handler = self.commands.get(name)
        if not handler:
            print(red(f"unknown command /{safe(name)}") + dim("  (/help lists commands; start with // to send a message beginning with '/')"))
            return
        if name not in self.SAFE_DURING_BACKGROUND and not (name == "summary" and not arg) \
                and name not in ("quit", "exit", "q"):
            if not self.wait_background():
                return
        handler(arg)

    # -- background compaction -------------------------------------------------
    def start_background(self, chat_id: int, reason: str):
        cancel = threading.Event()
        state = {"chat_id": chat_id, "cancel": cancel, "status": "compacting…",
                 "result": None, "reason": reason}
        n_ctx = self.client.n_ctx()

        def set_status(text: str):
            state["status"] = text

        def work():
            db, client = DB(self.cfg.db_path), Client(self.cfg)
            try:
                res = compaction.run(self.cfg, db, client, chat_id, self.est, n_ctx,
                                     progress=set_status, cancel=cancel)
                state["result"] = res
                if res.ok and not cancel.is_set():
                    set_status("preparing next turn…")
                    compaction.warm_cache(self.cfg, db, client, chat_id, self.est, n_ctx,
                                          progress=set_status, cancel=cancel)
            except Exception as e:  # never let a background failure kill the chat
                state["result"] = compaction.Result(False, f"compaction failed: {e}")
            finally:
                client.close()
                db.close()

        state["thread"] = threading.Thread(target=work, daemon=True)
        self.bg = state
        state["thread"].start()
        print(dim(f"[{reason}: compacting in the background. Keep reading or typing; "
                  "your next message waits for it if it isn't done]"))

    def wait_background(self) -> bool:
        """Block until the background compaction is done. False if the user gave up waiting."""
        if not self.bg or not self.bg["thread"].is_alive():
            self.report_background()
            return True
        status = Status()
        try:
            while self.bg["thread"].is_alive():
                status.show(f"waiting for compaction: {self.bg['status']}  (Ctrl+C to cancel it)")
                self.bg["thread"].join(0.5)
        except KeyboardInterrupt:
            self.bg["cancel"].set()
            status.show("cancelling compaction…")
            self.bg["thread"].join()
        finally:
            status.clear()
        self.report_background()
        return True

    def report_background(self):
        if not self.bg or self.bg["thread"].is_alive():
            return
        res, chat_id = self.bg["result"], self.bg["chat_id"]
        self.bg = None
        if res is None:
            return
        where = "" if chat_id == self.chat_id else f" (chat #{chat_id})"
        if res.ok:
            print(dim(f"[compacted{where}: the oldest {res.summarized} messages are now sent as a summary;"
                      " /summary to read it]"))
        else:
            print(yellow(f"! {safe(res.message)}{where}"))
        self.suggestion_count = len(self.db.suggestions())
        if res.suggestions:
            print(dim(f"[{len(res.suggestions)} new memory suggestions: /review]"))

    # -- display -----------------------------------------------------------
    def banner(self):
        for i, line in enumerate(AMOEBA_ART):
            print(green(line) + ("   " + bold("amoeba") if i == len(AMOEBA_ART) // 2 else ""))
        print()
        self.client.props()
        if self.client.props_error:
            print(red(f"! {safe(self.client.props_error)}"))
        else:
            vision = {True: "yes", False: "no", None: "?"}[self.client.vision()]
            limit = (f" (amoeba uses {self.cfg.context_limit:,})"
                     if self.cfg.context_limit and self.cfg.context_limit < self.client.n_ctx() else "")
            print(dim(f"{safe(self.client.model_name()) or 'model'} · server context {self.client.n_ctx():,}{limit}"
                      f" · vision {vision} · {self.cfg.server_url}"))
        self.show_chat(last=2)
        old = self.cfg.data_dir / "input_history"
        if old.exists():
            print()
            print(yellow(f"! {safe(str(old))} is no longer used: Up-arrow history is now kept"
                         " per chat in the database. It holds what you typed before; delete it"
                         f" when you like: rm {safe(shlex.quote(str(old)))}"))
        print()
        print(dim("Enter sends · Alt+Enter new line · /help for commands"))

    def show_chat(self, last: int = 2):
        if self.chat_id is None:
            print(bold(safe(self.draft["title"]) or "New chat")
                  + dim(" · saved when you send the first message · /list and /open for earlier chats"))
            return
        chat = self.db.get_chat(self.chat_id)
        msgs = self.db.messages(self.chat_id)
        print(bold(f"#{chat['id']} {safe(chat['title']) or '(new chat)'}") + dim(f" · {len(msgs)} messages"))
        if last and msgs:
            if len(msgs) > last:
                print(dim(f"  … {len(msgs) - last} earlier messages (/history to see more)"))
            # Earlier preview messages are shortened; the latest one is always shown in full.
            for block, truncate in ((msgs[-last:-1], 1500), (msgs[-1:], None)):
                if block:
                    print()
                    self.print_messages(block, truncate=truncate)

    def print_messages(self, msgs, truncate: int | None = None):
        atts = self.db.attachments_for_chat(self.chat_id)
        for i, m in enumerate(msgs):
            if i:
                print()
            label = cyan("you") if m["role"] == "user" else green("ai")
            print(f"{label} {dim(_when(m['created_at']))}")
            for a in atts.get(m["id"], []):
                print(dim(f"  [attached: {safe(a['name'])}{'' if a['data'] or a['text'] else ' (missing)'}]"))
            content, more = safe(m["content"]), ""
            if truncate and len(content) > truncate:
                content, more = content[:truncate], dim(f" …[{len(content) - truncate:,} more chars]")
            reply = m["role"] == "assistant"
            if reply and self.markdown:
                content = render(content, self.reply_width(), self.cfg.code_theme)
            content += more
            if TTY:
                content = wrap(content, margin=self.cfg.reply_margin)
            print(content)

    def reply_width(self) -> int:
        """Text width of a reply: the terminal minus the reply margins."""
        return Wrapper(margin=self.cfg.reply_margin).width

    # -- talking to the model ----------------------------------------------
    def stream(self, messages: list[dict], show: bool = True, **extra) -> StreamResult:
        res = StreamResult()
        status = Status()
        text, reasoning = [], []
        in_reasoning = False
        wrote = False
        wr = Wrapper(margin=self.cfg.reply_margin) if TTY else None
        md = Renderer(wr.width if wr else None, self.cfg.code_theme) if self.markdown else None
        put = wr.feed if wr else (lambda s: s)
        status.show("waiting for server…")
        try:
            for kind, val in self.client.stream_chat(messages, **extra):
                if kind == "progress":
                    total, done, cache = val.get("total", 0), val.get("processed", 0), val.get("cache", 0)
                    status.show(f"processing prompt {done:,}/{total:,} tokens"
                                + (f" ({cache:,} cached)" if cache else ""))
                elif kind == "reasoning":
                    reasoning.append(val)
                    if show and self.cfg.show_reasoning:
                        status.clear()
                        sys.stdout.write(put(dim(safe(val))))
                        sys.stdout.flush()
                        in_reasoning = wrote = True
                    else:
                        status.show("thinking…")
                elif kind == "content":
                    text.append(val)
                    if show:
                        status.clear()
                        if in_reasoning:
                            sys.stdout.write(put("\n\n"))
                            in_reasoning = False
                        sys.stdout.write(put(md.feed(val) if md else safe(val)))
                        sys.stdout.flush()
                        wrote = True
                    else:
                        status.show(f"generating… {len(''.join(text)):,} chars")
                elif kind == "done":
                    res.info = val
        except KeyboardInterrupt:
            res.interrupted = True
        except (httpx.HTTPError, ServerError) as e:
            res.error = str(e) or e.__class__.__name__
        finally:
            status.clear()
            if md and wrote:
                sys.stdout.write(put(md.finish()))   # closes any open style, even after Ctrl+C
            if wr and wrote:
                sys.stdout.write(wr.finish())
        if wrote:
            sys.stdout.write("\n")
        if res.interrupted:
            print(dim("[stopped]"))
        if res.error:
            print(red(f"! {safe(res.error)}"))
        res.text, res.reasoning = "".join(text), "".join(reasoning)
        return res

    def context(self):
        built = build(self.cfg, self.db, self.chat_id, self.client.n_ctx(), self.est)
        if built.dropped_now:
            later = (" they will be added to the summary after this reply;" if self.cfg.auto_compact
                     else " /compact adds them to the summary;")
            print(dim(f"[context full: {built.dropped_now} older messages had to be left out of this turn;"
                      f"{later} this turn reprocesses the whole prompt]"))
        for note in built.notes:
            print(yellow(f"! {note}"))
        return built

    def generate(self):
        built = self.context()
        res = self.stream(built.messages)
        if res.text or res.reasoning:
            meta = {"timings": res.info.get("timings"), "usage": res.info.get("usage"),
                    "finish_reason": res.info.get("finish_reason"), "interrupted": res.interrupted}
            self.db.add_message(self.chat_id, "assistant", res.text, reasoning=res.reasoning or None,
                                model=self.client.model_name() or None,
                                meta={k: v for k, v in meta.items() if v})
        elif res.error:
            print(dim("your message is saved; /retry to try again"))
        t = res.info.get("timings") or {}
        if t:
            actual = (t.get("prompt_n") or 0) + (t.get("cache_n") or 0)
            self.est.calibrate(built.chars, built.images, actual)
            if self.cfg.show_stats:
                print()   # a blank line between the reply and its stats
                print(dim(f"[prompt {t.get('prompt_n', 0):,} new + {t.get('cache_n', 0):,} cached tok"
                          f" in {(t.get('prompt_ms') or 0) / 1000:.1f}s · reply {t.get('predicted_n', 0):,} tok"
                          f" at {t.get('predicted_per_second') or 0:.1f} tok/s]"))
        if res.text and not res.error:
            used = ((t.get("prompt_n") or 0) + (t.get("cache_n") or 0) + (t.get("predicted_n") or 0)
                    if t else built.est_tokens + self.est.tokens(res.text))
            self.maybe_compact(built, used)

    def maybe_compact(self, built, used_tokens: int):
        """Start a background compaction when the context is nearly full (or has a gap)."""
        if not self.cfg.auto_compact or (self.bg and self.bg["thread"].is_alive()):
            return
        if built.gap:
            self.start_background(self.chat_id, f"{built.gap} older messages aren't in the summary yet")
        elif used_tokens >= built.budget * self.cfg.compact_at:
            pct = round(100 * used_tokens / built.budget)
            self.start_background(self.chat_id, f"context {pct}% full")

    def ask_side_question(self, instruction: str, **extra) -> StreamResult:
        """Ask about the chat without saving anything. Reuses the cached prompt prefix."""
        built = self.context()
        msgs = merge_same_role(built.messages + [{"role": "user", "content": instruction}])
        return self.stream(msgs, show=False, **extra)

    def send(self, text: str, typed: str | None = None):
        """typed: the input as the user wrote it (e.g. with the leading '//'), for putting
        back into the prompt if the message isn't sent."""
        sent_text, found, errors = collect_inline(text)
        for e in errors:
            print(red(f"! {safe(e)}"))
        if found:
            # Any "@path" naming an existing file attaches it, including in pasted text:
            # show exactly which files would go out. Only a yes sends them: pasted text
            # naming @~/.ssh/id_rsa must not go out with a press of Enter.
            print(dim("This message attaches:"))
            for full, a in found:
                print(f"  {safe(str(full))}  " + dim(f"({a.describe()})"))
            if not ask_yes("Send it with these files? [y/N] ", default=False):
                self.next_default = typed or text
                print(dim("not sent; your message is back in the prompt"))
                return
        # A running compaction must finish first: saving this message mid-compaction would
        # race it, and the reply would compete with it for the server (and miss its cache).
        self.wait_background()
        text = sent_text
        inline = [a for _, a in found]
        attachments = self.pending + inline
        if any(a.kind == "image" for a in attachments) and self.client.vision() is False:
            print(yellow("! the server reports no vision support; the image will probably be ignored"))
        if self.chat_id is None:
            self.save_new_chat()
        mid = self.db.add_message(self.chat_id, "user", text)
        if typed is not None:
            self.history.link(typed, mid)
        for a in attachments:
            self.db.add_attachment(mid, a.kind, a.name, a.mime, data=a.data, text=a.text)
        self.pending = []
        chat = self.db.get_chat(self.chat_id)
        if not chat["title"]:
            first = next((ln for ln in text.splitlines() if ln.strip()), "")
            title = _one_line(first, 60) or (attachments[0].name if attachments else "")
            self.db.update_chat(self.chat_id, title=title)
        self.generate()

    def save_new_chat(self):
        """Save the new chat: its first message is about to be stored."""
        self.chat_id = self.db.create_chat(self.draft["title"], self.draft["system_prompt"])
        self.history.save(self.chat_id)

    def not_saved(self, what: str = "nothing in this chat yet") -> bool:
        """True (after saying so) if the current chat is a new one that isn't saved yet."""
        if self.chat_id is None:
            print(dim(what))
            return True
        return False

    # -- chat commands -------------------------------------------------------
    def cmd_help(self, arg):
        print(HELP.rstrip())

    def switch(self, chat_id: int | None, title: str = ""):
        """Go to a saved chat, or with None to a new one (not saved until its first message)."""
        self.chat_id = chat_id
        self.draft = {"title": title, "system_prompt": None}
        self.history.switch(chat_id)
        self.show_chat(last=2)

    def cmd_new(self, arg):
        self.switch(None, arg)

    def cmd_list(self, arg):
        rows = self.db.list_chats(int(arg) if arg.isdigit() else 20)
        if self.chat_id is None:
            print(f"* {'new':<5} {dim('(not saved yet)')}"
                  + (f"  {safe(self.draft['title'])}" if self.draft["title"] else ""))
        elif not rows:
            print(dim("no chats yet"))
        for c in rows:
            mark = "*" if c["id"] == self.chat_id else " "
            print(f"{mark} #{c['id']:<4} {dim(_when(c['updated_at']))} {c['n']:>4} msgs  "
                  f"{safe(c['title']) or '(untitled)'}")

    def resolve_chat(self, arg: str):
        arg = arg.strip().lstrip("#")
        if arg.isdigit():
            chat = self.db.get_chat(int(arg))
            if not chat:
                print(red(f"no chat #{arg}"))
            return chat
        matches = self.db.find_chats_by_title(arg)
        if len(matches) == 1:
            return matches[0]
        if not matches:
            print(red(f"no chat title contains {arg!r}"))
        else:
            print(dim("several chats match, use the number:"))
            for c in matches[:15]:
                print(f"  #{c['id']:<4} {safe(c['title'])}")
        return None

    def cmd_open(self, arg):
        if not arg:
            return self.cmd_list("")
        chat = self.resolve_chat(arg)
        if chat:
            self.switch(chat["id"])

    def cmd_rename(self, arg):
        if not arg:
            print(dim("usage: /rename <new title>"))
            return
        if self.chat_id is None:
            self.draft["title"] = arg
            print(dim(f"renamed to {arg!r} (saved with your first message)"))
            return
        self.db.update_chat(self.chat_id, title=arg)
        print(dim(f"renamed to {arg!r}"))

    def cmd_title(self, arg):
        if arg:
            return self.cmd_rename(arg)
        if not self.db.message_count(self.chat_id):
            print(dim("nothing to title yet"))
            return
        res = self.ask_side_question(TITLE_PROMPT, max_tokens=32)
        title = next((ln for ln in res.text.splitlines() if ln.strip()), "").strip(" \"'*#`.")
        if title:
            self.db.update_chat(self.chat_id, title=title[:80])
            print(dim(f"titled {safe(title[:80])!r}"))

    def cmd_delete(self, arg):
        if not arg and self.not_saved("this chat isn't saved yet; nothing to delete"):
            return
        chat = self.resolve_chat(arg) if arg else self.db.get_chat(self.chat_id)
        if not chat:
            return
        n = self.db.message_count(chat["id"])
        answer = input(f"Delete #{chat['id']} {safe(chat['title']) or '(untitled)'!r} and its {n} messages? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            return
        self.db.delete_chat(chat["id"])
        print(dim("deleted"))
        if chat["id"] == self.chat_id:
            self.switch(None)

    def cmd_search(self, arg):
        if not arg:
            print(dim("usage: /search <words>"))
            return
        rows = self.db.search(arg)
        if not rows:
            print(dim("no matches"))
        for r in rows:
            print(f"#{r['chat_id']:<4} {bold(_one_line(r['title'] or '(untitled)', 40))} "
                  f"{dim(r['role'] + ':')} {_one_line(r['snippet'], 90)}")

    def cmd_history(self, arg):
        if self.not_saved():
            return
        msgs = self.db.messages(self.chat_id)
        n = int(arg) if arg.isdigit() else 10
        self.print_messages(msgs[-n:])

    def cmd_system(self, arg):
        chat = self.draft if self.chat_id is None else self.db.get_chat(self.chat_id)
        if not arg:
            if chat["system_prompt"] is None:
                print(dim("using config default:"), safe(self.cfg.system_prompt) or dim("(none)"))
            else:
                print(safe(chat["system_prompt"]) or dim("(none)"))
            return
        value = None if arg == "-" else ("" if arg == "none" else arg)
        if self.chat_id is None:
            self.draft["system_prompt"] = value
            print(dim("system prompt set (saved with your first message)"))
            return
        self.db.update_chat(self.chat_id, system_prompt=value)
        print(dim("system prompt updated (the next reply reprocesses the full prompt)"))

    def editor(self, initial: str = "", suffix: str = ".md") -> str | None:
        editor = self.cfg.editor or os.environ.get("VISUAL") or os.environ.get("EDITOR")
        if not editor:
            editor = next((e for e in ("nano", "vim", "vi") if subprocess.run(
                ["which", e], capture_output=True).returncode == 0), "vi")
        with tempfile.NamedTemporaryFile("w+", suffix=suffix, delete=False) as f:
            f.write(initial)
            path = f.name
        try:
            if subprocess.run([*shlex.split(editor), path]).returncode != 0:
                print(red("! editor exited with an error; nothing changed"))
                return None
            return Path(path).read_text()
        finally:
            os.unlink(path)

    def cmd_edit(self, arg):
        text = self.editor(arg)
        if text and text.strip():
            print(cyan("you ") + dim(f"({len(text):,} chars from editor)"))
            self.send(text.rstrip())

    def cmd_retry(self, arg):
        msgs = self.db.messages(self.chat_id)
        if msgs and msgs[-1]["role"] == "assistant":
            self.db.delete_message(msgs[-1]["id"])
            msgs = msgs[:-1]
        if not msgs or msgs[-1]["role"] != "user":
            print(dim("nothing to retry"))
            return
        self.generate()

    def cmd_undo(self, arg):
        msgs = self.db.messages(self.chat_id)
        if not msgs:
            print(dim("nothing to undo"))
            return
        atts = self.db.attachments_for_chat(self.chat_id)
        if msgs[-1]["role"] == "assistant":
            self.db.delete_message(msgs.pop()["id"])
        if msgs and msgs[-1]["role"] == "user":
            last = msgs.pop()
            for a in atts.get(last["id"], []):
                if a["data"] or a["text"]:
                    self.pending.append(Attachment(a["kind"], a["name"], a["mime"], a["data"], a["text"]))
            self.db.delete_message(last["id"])      # (and the input that sent it)
            self.history.reload()
            self.next_default = last["content"]
        print(dim("removed the last exchange; your message is back in the prompt"))

    # -- attachments ---------------------------------------------------------
    def _add_pending(self, a: Attachment):
        if a.kind == "image" and self.client.vision() is False:
            print(yellow("! the server reports no vision support"))
        self.pending.append(a)
        print(dim(f"[attached {a.describe()} — sent with your next message]"))

    def cmd_file(self, arg):
        if not arg:
            print(dim("usage: /file <path> [path...]"))
            return
        for path in shlex.split(arg):
            try:
                self._add_pending(att.from_path(path))
            except AttachError as e:
                print(red(f"! {safe(str(e))}"))

    def cmd_image(self, arg):
        try:
            if not arg:
                self._add_pending(att.from_clipboard())
                return
            for path in shlex.split(arg):
                a = att.from_path(path)
                if a.kind != "image":
                    print(red(f"! {safe(path)} is not an image (use /file for documents)"))
                    continue
                self._add_pending(a)
        except AttachError as e:
            print(red(f"! {safe(str(e))}"))

    def cmd_pending(self, arg):
        if not self.pending:
            print(dim("no pending attachments"))
        for i, a in enumerate(self.pending, 1):
            print(f"  {i}. {a.describe()}")

    def cmd_drop(self, arg):
        self.pending = []
        print(dim("pending attachments discarded"))

    # -- memories --------------------------------------------------------------
    def cmd_remember(self, arg):
        chat_only = arg.startswith("-c ")
        content = arg[3:].strip() if chat_only else arg
        if not content:
            print(dim("usage: /remember <text>   or   /remember -c <text> (this chat only)"))
            return
        if chat_only and self.chat_id is None:
            print(dim("this chat isn't saved yet, so it can't have its own memories: send a"
                      " message first, or use /remember <text> for a memory in every chat"))
            return
        mid = self.db.add_memory(content, chat_id=self.chat_id if chat_only else None)
        print(dim(f"remembered (#{mid}{', this chat only' if chat_only else ''})"))

    def cmd_memories(self, arg):
        if arg == "edit":
            return self.edit_memories()
        mems = self.db.memories(self.chat_id)
        if not mems:
            print(dim("no memories yet (/remember <text>)"))
        for m in mems:
            scope = dim(" (this chat)") if m["chat_id"] else ""
            body = safe(m["content"]).strip().replace("\n", "\n      ")
            label = bold(f"#{m['id']:<3}")
            print(f"{label}{scope} {body}")

    def edit_memories(self):
        mems = self.db.memories(self.chat_id)
        lines = ["# Each memory starts with a line '=== <id>'. Add new ones under '=== new'.",
                 "# Append ' chat' to the marker to scope a new memory to this chat only."
                 if self.chat_id is not None else
                 "# This chat isn't saved yet, so new memories here are for every chat.",
                 "# Delete a block to forget that memory. These header lines are ignored.", ""]
        for m in mems:
            lines += [f"=== {m['id']}{' chat' if m['chat_id'] else ''}", m["content"].strip(), ""]
        lines += ["=== new", ""]
        text = self.editor("\n".join(lines))
        if text is None:
            return
        blocks: list[tuple[str, bool, list[str]]] = []
        for line in text.splitlines():
            marker = re.match(r"^===\s+(\S+)(\s+chat)?\s*$", line)
            if marker:
                blocks.append((marker.group(1), bool(marker.group(2)), []))
            elif blocks:
                blocks[-1][2].append(line)
        existing = {m["id"]: m for m in mems}
        seen, added, changed = set(), 0, 0
        for key, chat_only, body in blocks:
            content = "\n".join(body).strip()
            if key.isdigit() and int(key) in existing:
                seen.add(int(key))
                if content and content != existing[int(key)]["content"].strip():
                    self.db.update_memory(int(key), content)
                    changed += 1
                elif not content:
                    seen.discard(int(key))
            elif content and chat_only and self.chat_id is None:
                # Never made global instead: it was meant for this chat alone.
                print(yellow("! not added (this chat isn't saved yet; send a message first):"))
                print(f"  {safe(content)}")
            elif content:
                self.db.add_memory(content, chat_id=self.chat_id if chat_only else None)
                added += 1
        removed = [i for i in existing if i not in seen]
        if removed:
            answer = input(f"Forget {len(removed)} memories ({', '.join(f'#{i}' for i in removed)})? [y/N] ")
            if answer.strip().lower() in ("y", "yes"):
                for i in removed:
                    self.db.delete_memory(i)
            else:
                removed = []
        print(dim(f"memories: {added} added, {changed} changed, {len(removed)} forgotten"))

    def cmd_forget(self, arg):
        ids = [int(x.lstrip("#")) for x in arg.replace(",", " ").split() if x.lstrip("#").isdigit()]
        if not ids:
            print(dim("usage: /forget <id> [id...]   (see /memories)"))
        for i in ids:
            print(dim(f"forgot #{i}") if self.db.delete_memory(i) else red(f"no memory #{i}"))

    def cmd_distill(self, arg):
        if not self.db.message_count(self.chat_id):
            print(dim("nothing to distill yet"))
            return
        res = self.ask_side_question(DISTILL_PROMPT)
        if res.error or res.interrupted:
            return
        facts = [ln.strip()[2:].strip() for ln in res.text.splitlines()
                 if ln.strip().startswith(("- ", "* "))]
        if not facts:
            print(dim("no new memories suggested"))
            return
        print(dim("Suggested memories: [y]es  [n]o  [e]dit  [q]uit"))
        saved = 0
        for fact in facts:
            print(f"  {safe(fact)}")
            answer = input("  save? [y/n/e/q] ").strip().lower()
            if answer == "q":
                break
            if answer == "e":
                fact = pt_prompt("  edit: ", default=fact).strip()
                answer = "y" if fact else "n"
            if answer in ("y", "yes"):
                self.db.add_memory(fact)
                saved += 1
        print(dim(f"saved {saved} memories"))

    # -- misc ------------------------------------------------------------------
    def cmd_context(self, arg):
        if self.not_saved():
            return
        if arg == "reset":
            self.db.update_chat(self.chat_id, context_start_id=0)
            print(dim("the full history will be sent again (trimmed, and compacted if needed, when it doesn't fit)"))
            return
        built = build(self.cfg, self.db, self.chat_id, self.client.n_ctx(), self.est)
        chat = self.db.get_chat(self.chat_id)
        sys_len = len(system_text(self.cfg, chat, self.db.memories(self.chat_id)))
        pct = round(100 * built.est_tokens / built.budget)
        print(f"~{built.est_tokens:,} of {built.budget:,} tokens ({pct}%; {built.reserve:,} more reserved for the reply)")
        print(dim(f"system prompt + memories + summary: {sys_len:,} chars · messages sent word for word:"
                  f" {self.db.message_count(self.chat_id) - built.hidden} · older messages: {built.hidden}"
                  + (f", {built.gap} of them not in the summary" if built.gap else
                     (" (all covered by the summary)" if built.hidden else ""))))
        if self.cfg.auto_compact:
            print(dim(f"auto-compaction at {round(self.cfg.compact_at * 100)}% · estimate"
                      f" {self.est.chars_per_token:.1f} chars/token"))

    # -- summary / compaction ---------------------------------------------------
    def cmd_compact(self, arg):
        if not self.db.message_count(self.chat_id):
            print(dim("nothing to compact yet"))
            return
        self.start_background(self.chat_id, "/compact")

    def _summary_coverage(self, chat) -> tuple[int, int]:
        msgs = self.db.messages(self.chat_id)
        upto = chat["summary_upto_id"] or 0
        return sum(1 for m in msgs if m["id"] <= upto), len(msgs)

    def cmd_summary(self, arg):
        if self.not_saved():
            return
        chat = self.db.get_chat(self.chat_id)
        if arg == "edit":
            text = self.editor(chat["summary"] or "")
            if text is None:
                return
            if not text.strip():
                print(dim("empty summary; nothing changed (use /summary clear to remove it)"))
                return
            upto = chat["summary_upto_id"]
            if not chat["summary"]:
                built = build(self.cfg, self.db, self.chat_id, self.client.n_ctx(), self.est)
                msgs = self.db.messages(self.chat_id)
                upto = msgs[built.hidden - 1]["id"] if built.hidden else 0
            self.db.set_summary(self.chat_id, text.strip(), upto)
            print(dim("summary saved (the next reply reprocesses the prompt once)"))
            return
        if arg == "clear":
            if not chat["summary"]:
                print(dim("no summary to clear"))
                return
            if input("Remove this chat's summary? Older messages it covered will be summarized"
                     " again at the next compaction. [y/N] ").strip().lower() in ("y", "yes"):
                self.db.set_summary(self.chat_id, None, 0)
                print(dim("summary removed"))
            return
        if not chat["summary"]:
            print(dim("no summary yet: one is written automatically when the chat nears the context"
                      " limit, or now with /compact"))
            return
        covered, total = self._summary_coverage(chat)
        when = _when(chat["summary_updated_at"]) if chat["summary_updated_at"] else "?"
        print(dim(f"Summary covering the first {covered} of {total} messages (updated {when};"
                  " /summary edit to correct it):"))
        print()
        summary = (render(chat["summary"], self.reply_width(), self.cfg.code_theme) if self.markdown
                   else safe(chat["summary"]))
        print(wrap(summary, margin=self.cfg.reply_margin) if TTY else summary)

    def cmd_review(self, arg):
        rows = self.db.suggestions()
        if not rows:
            print(dim("no memory suggestions"))
            return
        print(dim("Memory suggestions: [g]lobal (all chats) · [c]hat only · [e]dit · [n]o (discard)"
                  " · [s]kip for now · [q]uit"))
        for r in rows:
            content = r["content"]
            source = f"  (from #{r['chat_id']} {safe(r['title'])})" if r["chat_id"] else ""
            print(f"  {safe(content)}" + dim(source))
            while True:
                answer = input("  [g/c/e/n/s/q] ").strip().lower()
                if answer == "e":
                    content = pt_prompt("  edit: ", default=content).strip() or content
                    continue
                if answer in ("g", "c", "n", "s", "q"):
                    break
            if answer == "q":
                break
            if answer in ("g", "c"):
                self.db.add_memory(content, chat_id=r["chat_id"] if answer == "c" else None)
            if answer in ("g", "c", "n"):
                self.db.delete_suggestion(r["id"])
        self.suggestion_count = len(self.db.suggestions())
        print(dim(f"{self.suggestion_count} suggestions left"))

    def cmd_export(self, arg):
        parts = shlex.split(arg)
        fmt = parts[0] if parts else "markdown"
        if self.not_saved("nothing to export yet"):
            return
        if fmt not in exporters.FORMATS:
            print(red(f"! format must be one of: {', '.join(exporters.FORMATS)}"))
            return
        default = {"markdown": f"chat-{self.chat_id}-markdown",
                   "jsonl": f"chat-{self.chat_id}.jsonl"}[fmt]
        out = Path(parts[1] if len(parts) > 1 else default).expanduser()
        if not confirm_replace(exporters.output_paths(self.db, fmt, [self.chat_id], out)):
            print(dim("nothing exported"))
            return
        getattr(exporters, f"export_{fmt}")(self.db, [self.chat_id], out)
        print(dim(f"exported to {safe(str(out.resolve()))}"))

    def cmd_info(self, arg):
        self.client.props(refresh=True)
        print(f"server   {self.cfg.server_url}"
              + (red(f"  ! {safe(self.client.props_error)}") if self.client.props_error else ""))
        if not self.client.props_error:
            print(f"model    {safe(self.client.model_name())}")
            print(f"context  {self.client.n_ctx():,} tokens"
                  + (f" (limited to {self.cfg.context_limit:,} by config)" if self.cfg.context_limit else ""))
            print(f"vision   {self.client.vision()}")
        print(f"config   {self.cfg.path}{'' if self.cfg.path.exists() else ' (not created; run: amoeba config)'}")
        print(f"database {self.cfg.db_path}")
        print(f"chat     {'new (not saved yet)' if self.chat_id is None else f'#{self.chat_id}'}")

    def cmd_quit(self, arg):
        raise Quit
