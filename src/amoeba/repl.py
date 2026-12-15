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
from amoeba.clipboard import ClipboardError, copy_text
from amoeba.config import Config
from amoeba.context import Estimator, build, merge_same_role, system_text
from amoeba.db import DB
from amoeba.private import existing

TTY = sys.stdout.isatty()


def _style(code: str):
    """Make a function that wraps text in an ANSI style, only when output is a terminal.

    Args:
        code: The SGR code, e.g. "31" for red.

    Returns:
        A function that takes text and returns it styled.
    """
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
  /copy                      copy the last reply to the clipboard as Markdown,
                             without the margin and line wrapping. Needs
                             wl-copy (Wayland) or xclip (X11)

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
    """Raised by /quit to end the chat loop."""


@dataclass
class StreamResult:
    """What a streamed reply returned.

    Attributes:
        text: The reply's text.
        reasoning: The model's reasoning text.
        info: The final event's "timings", "usage" and "finish_reason".
        interrupted: Whether the user stopped the reply with Ctrl+C.
        error: Why the request failed, or None.
    """

    text: str = ""
    reasoning: str = ""
    info: dict = field(default_factory=dict)
    interrupted: bool = False
    error: str | None = None


class Status:
    """A transient one-line status (e.g. prompt progress) that disappears on output.

    Attributes:
        shown: Whether a status is on the screen now.
    """

    def __init__(self):
        """Create a status line with nothing shown."""
        self.shown = False

    def show(self, msg: str):
        """Show a status, replacing the current one. Nothing is shown when output isn't a terminal.

        Args:
            msg: The status text.
        """
        if TTY:
            sys.stdout.write("\r\x1b[K" + dim(msg))
            sys.stdout.flush()
            self.shown = True

    def clear(self):
        """Remove the status from the screen, if one is shown."""
        if self.shown:
            sys.stdout.write("\r\x1b[K")
            sys.stdout.flush()
            self.shown = False


def collect_inline(text: str) -> tuple[str, list[tuple[Path, Attachment]], list[str]]:
    """Find @path references to existing files and load them as attachments.

    Args:
        text: The message as typed.

    Returns:
        The text with each attached @path replaced by the file name, the (full path,
        attachment) pairs, and the errors for files that couldn't be loaded.
    """
    found: list[tuple[Path, Attachment]] = []
    errors: list[str] = []

    def attach(match):
        """Load the file a @path match names, if it exists.

        Args:
            match: The @path match.

        Returns:
            The file name to put in the text, or the match unchanged if no file was attached.
        """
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
    """Ask a y/n question.

    Args:
        question: The question, with its [y/N] hint.
        default: The answer Enter gives.

    Returns:
        True for yes; Ctrl+C or Ctrl+D mean no.
    """
    try:
        answer = input(question).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes") or (default and not answer)


def confirm_replace(paths: list[Path]) -> bool:
    """Ask before an export or backup replaces files that are already there.

    A typo or a pasted "/export jsonl ~/.bashrc" would otherwise destroy them.

    Args:
        paths: The files that would be written.

    Returns:
        True when nothing is there or the answer is yes; Enter and no terminal mean no.

    Raises:
        UnsafeTarget: One of the paths is a symbolic link.
    """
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


HISTORY_KEEP = 1000


class ChatHistory(History):
    """Up-arrow history of the current chat, kept in the database.

    Deleting a chat deletes what was typed in it, and deleting a message (/undo) deletes
    the input that sent it. With input_history = false it is kept in memory for this
    session only.

    A new chat that isn't saved yet (chat_id None) keeps its inputs in memory; save()
    stores them once the chat is saved, and they are gone if it never is.

    prompt_toolkit reloads the history at every prompt, so switch() takes effect at the
    next one.

    Attributes:
        chat_id: The current chat, or None for a new one that isn't saved yet.
        keep: Whether inputs are kept in the database (input_history).
        session_only: With keep=False, the inputs typed in each chat, by chat id.
        unsaved: The inputs typed in a new chat that isn't saved yet.
        last: The id and text of the latest stored input, or None.
    """

    def __init__(self, db: DB, chat_id: int | None, keep: bool = True):
        """Create the history for a chat.

        Args:
            db: The database.
            chat_id: The current chat, or None for a new one.
            keep: Keep inputs in the database for later sessions.
        """
        super().__init__()
        self.db, self.chat_id, self.keep = db, chat_id, keep
        self.session_only: dict[int, list[str]] = {}
        self.unsaved: list[str] = []
        self.last: tuple[int, str] | None = None

    def switch(self, chat_id: int | None):
        """Show another chat's history from the next prompt on.

        Args:
            chat_id: The chat, or None for a new one.
        """
        self.chat_id = chat_id
        self.unsaved = []
        self.reload()

    def save(self, chat_id: int):
        """Keep what was typed in the new chat, which was just saved.

        Args:
            chat_id: The id the new chat was saved as.
        """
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
        """Load the current chat's history for prompt_toolkit.

        Returns:
            The inputs, most recent first.
        """
        if self.chat_id is None:
            return self.unsaved[::-1]
        if self.keep:
            return self.db.inputs(self.chat_id)
        return self.session_only.get(self.chat_id, [])[::-1]

    def store_string(self, string: str):
        """Store an input as the user sends it, keeping at most HISTORY_KEEP per chat.

        Args:
            string: The input.
        """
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
        """Tie the latest input to the message it sent, if `typed` is that input.

        Args:
            typed: The input as the user typed it.
            message_id: The id of the message it sent.
        """
        if self.last and self.last[1].rstrip() == typed:
            self.db.link_input(self.last[0], message_id)
            self.last = None


def chat_history(cfg: Config, db: DB, chat_id: int | None) -> ChatHistory:
    """Create the Up-arrow history for the session.

    With input_history = false, inputs stored by earlier sessions are deleted.

    Args:
        cfg: The settings: input_history is used.
        db: The database.
        chat_id: The chat to start in, or None for a new one.

    Returns:
        The history.
    """
    if not cfg.input_history:
        db.delete_inputs()
    return ChatHistory(db, chat_id, keep=cfg.input_history)


def _one_line(text: str, width: int = 70) -> str:
    """Shorten text to one line for lists.

    Args:
        text: The text; control characters are removed.
        width: The most characters to keep.

    Returns:
        The text with its whitespace collapsed, cut with "…" if it is too long.
    """
    text = " ".join(safe(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


class Repl:
    """The interactive chat: the prompt loop and its /commands.

    Attributes:
        cfg: The settings.
        db: The database.
        client: The server connection.
        chat_id: The current chat, or None for a new one that isn't saved yet.
        draft: The new chat's title and system prompt, used when it is saved.
        est: The token estimator, calibrated as replies come in.
        markdown: Whether replies are rendered as Markdown.
        pending: Attachments to send with the next message.
        next_default: Text to put in the next prompt, e.g. a message that wasn't sent.
        history: The Up-arrow history.
        session: The prompt_toolkit session.
        bg: The background compaction's thread, cancel event, status, result, chat and
            reason; None if none is running or waiting to be reported.
        suggestion_count: How many memory suggestions wait for /review.
        commands: The handler for each command name.
    """

    def __init__(self, cfg: Config, db: DB, client: Client, chat_id: int | None,
                 title: str = "", system_prompt: str | None = None):
        """Set up the chat session.

        Args:
            cfg: The settings.
            db: The database.
            client: The server connection.
            chat_id: The chat to open; None for a new chat, saved (with this title and system
                prompt) when the first message is sent.
            title: The new chat's title.
            system_prompt: The new chat's system prompt; None to use the config's.
        """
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
            """Send the input when Enter is pressed.

            Args:
                event: The key press.
            """
            event.current_buffer.validate_and_handle()

        @kb.add("escape", "enter")
        def _newline(event):
            """Insert a new line when Alt+Enter (or Esc, Enter) is pressed.

            Args:
                event: The key press.
            """
            event.current_buffer.insert_text("\n")

        self.history = chat_history(cfg, db, chat_id)
        self.session = PromptSession(
            history=self.history,
            key_bindings=kb,
            multiline=True,
            prompt_continuation=lambda width, line, soft: [("class:arrow", "▌"),
                                                           ("", " " * (width - 1))],
            input_processors=[WordWrapProcessor(
                lambda: get_cwidth("".join(t for _, t, *_ in self.prompt_message())))],
            refresh_interval=0.5,   # keeps the background-compaction indicator current
            style=Style.from_dict({"arrow": "ansicyan bold",
                                   "tags": "ansibrightblack"}),
        )
        self.bg: dict | None = None
        self.suggestion_count = len(db.suggestions())
        self.commands = {
            "help": self.cmd_help, "h": self.cmd_help, "?": self.cmd_help,
            "new": self.cmd_new, "list": self.cmd_list, "ls": self.cmd_list,
            "open": self.cmd_open, "rename": self.cmd_rename, "title": self.cmd_title,
            "delete": self.cmd_delete, "search": self.cmd_search, "history": self.cmd_history,
            "system": self.cmd_system, "edit": self.cmd_edit, "retry": self.cmd_retry,
            "undo": self.cmd_undo, "copy": self.cmd_copy, "file": self.cmd_file, "image": self.cmd_image,
            "pending": self.cmd_pending, "drop": self.cmd_drop,
            "remember": self.cmd_remember, "memories": self.cmd_memories,
            "forget": self.cmd_forget, "distill": self.cmd_distill,
            "compact": self.cmd_compact, "summary": self.cmd_summary, "review": self.cmd_review,
            "context": self.cmd_context, "export": self.cmd_export, "info": self.cmd_info,
            "quit": self.cmd_quit, "exit": self.cmd_quit, "q": self.cmd_quit,
        }

    def run(self):
        """Run the chat loop until the user quits.

        Commands and messages that fail are reported and the session goes on. A running
        background compaction is cancelled on the way out.
        """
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
            print()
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
        """Report a command or message that failed.

        Args:
            e: The error.
            command: The command that failed, or None for a message.
            unsaved: Whether the message wasn't stored; it is then put back in the prompt.
            typed: The input as the user typed it.
        """
        what = f"{safe(command)} failed" if command else "sending failed"
        detail = str(e) or e.__class__.__name__
        print(red(f"! {what}: {safe(detail)}"))
        if unsaved:
            self.next_default = typed
            print(dim("your message wasn't sent; it is back in the prompt"))
        elif command is None:
            print(dim("your message is saved; /retry to try again"))

    def prompt_message(self) -> FormattedText:
        """Build the prompt, with tags for compaction, memory suggestions and attachments.

        Returns:
            The prompt's formatted text.
        """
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
                              "forget", "copy"}

    def dispatch(self, line: str):
        """Run a /command.

        Commands that change the chat first wait for a running background compaction.

        Args:
            line: The input line, starting with '/'.
        """
        m = re.match(r"/(\S+)\s*(.*)", line, re.S)
        name, arg = m.group(1).lower(), m.group(2).strip()
        handler = self.commands.get(name)
        if not handler:
            print(red(f"unknown command /{safe(name)}") + dim("  (/help lists commands; start with // to send a message beginning with '/')"))
            return
        if name not in self.SAFE_DURING_BACKGROUND and not (name == "summary" and not arg) \
                and name not in ("quit", "exit", "q"):
            self.wait_background()
        handler(arg)

    def start_background(self, chat_id: int, reason: str):
        """Start compacting a chat in a background thread.

        Args:
            chat_id: The chat to compact.
            reason: Why, shown to the user (e.g. "context 87% full").
        """
        cancel = threading.Event()
        state = {"chat_id": chat_id, "cancel": cancel, "status": "compacting…",
                 "result": None, "reason": reason}
        n_ctx = self.client.n_ctx()

        def set_status(text: str):
            """Set the status shown in the prompt.

            Args:
                text: The status.
            """
            state["status"] = text

        def work():
            """Compact the chat, then warm the server's cache for the next turn.

            It uses its own database connection and client. Errors become the result instead of
            ending the thread.
            """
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

    def wait_background(self):
        """Block until the background compaction is done; Ctrl+C cancels it.

        Its result is reported afterwards.
        """
        if not self.bg or not self.bg["thread"].is_alive():
            self.report_background()
            return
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

    def report_background(self):
        """Report a finished background compaction and clear it.

        Nothing happens while one is still running.
        """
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

    def banner(self):
        """Print the start screen: logo, server details and the current chat."""
        for i, line in enumerate(AMOEBA_ART):
            print(green(line) + ("   " + bold("amoeba-chat") if i == len(AMOEBA_ART) // 2 else ""))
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
        """Print the current chat's title and its last messages.

        Args:
            last: How many messages to show; earlier ones are shortened, the latest is shown in
                full.
        """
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
            for block, truncate in ((msgs[-last:-1], 1500), (msgs[-1:], None)):
                if block:
                    print()
                    self.print_messages(block, truncate=truncate)

    def print_messages(self, msgs, truncate: int | None = None):
        """Print messages from the current chat as history.

        Args:
            msgs: The message rows.
            truncate: Shorten messages longer than this many characters; None for no limit.
        """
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
        """Get the text width of a reply: the terminal minus the reply margins.

        Returns:
            The width in columns.
        """
        return Wrapper(margin=self.cfg.reply_margin).width

    def stream(self, messages: list[dict], show: bool = True, **extra) -> StreamResult:
        """Send messages to the model and print the reply as it streams in.

        Ctrl+C stops the reply; what arrived so far is kept.

        Args:
            messages: The request's messages.
            show: Print the reply; if False only a status line is shown.
            **extra: Further request fields, such as max_tokens.

        Returns:
            The reply, with how it ended.
        """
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
        """Build the prompt for the current chat and report trimming and notes.

        Returns:
            The built prompt.
        """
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
        """Get the model's reply to the current chat, store it and print timing stats.

        A compaction is started afterwards if the context is nearly full.
        """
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
                print()
                print(dim(f"[prompt {t.get('prompt_n', 0):,} new + {t.get('cache_n', 0):,} cached tok"
                          f" in {(t.get('prompt_ms') or 0) / 1000:.1f}s · reply {t.get('predicted_n', 0):,} tok"
                          f" at {t.get('predicted_per_second') or 0:.1f} tok/s]"))
        if res.text and not res.error:
            used = ((t.get("prompt_n") or 0) + (t.get("cache_n") or 0) + (t.get("predicted_n") or 0)
                    if t else built.est_tokens + self.est.tokens(res.text))
            self.maybe_compact(built, used)

    def maybe_compact(self, built, used_tokens: int):
        """Start a background compaction when the context is nearly full (or has a gap).

        Args:
            built: The prompt that was just sent.
            used_tokens: The tokens the prompt and reply took.
        """
        if not self.cfg.auto_compact or (self.bg and self.bg["thread"].is_alive()):
            return
        if built.gap:
            self.start_background(self.chat_id, f"{built.gap} older messages aren't in the summary yet")
        elif used_tokens >= built.budget * self.cfg.compact_at:
            pct = round(100 * used_tokens / built.budget)
            self.start_background(self.chat_id, f"context {pct}% full")

    def ask_side_question(self, instruction: str, **extra) -> StreamResult:
        """Ask about the chat without saving anything. Reuses the cached prompt prefix.

        Args:
            instruction: The question, added as a last user message.
            **extra: Further request fields, such as max_tokens.

        Returns:
            The reply, which isn't printed.
        """
        built = self.context()
        msgs = merge_same_role(built.messages + [{"role": "user", "content": instruction}])
        return self.stream(msgs, show=False, **extra)

    def send(self, text: str, typed: str | None = None):
        """Send a message with its attachments and get the reply.

        Files named with @path are listed and only sent after a yes. A new chat is saved
        first, and a chat without a title gets one from the message.

        Args:
            text: The message.
            typed: The input as the user wrote it (e.g. with the leading '//'), for putting back
                into the prompt if the message isn't sent.
        """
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
        """Check whether the current chat is a new one that isn't saved yet, saying so if it is.

        Args:
            what: What to print if it isn't saved.

        Returns:
            True if it isn't saved.
        """
        if self.chat_id is None:
            print(dim(what))
            return True
        return False

    def cmd_help(self, arg):
        """/help: print the list of commands.

        Args:
            arg: The text after the command name. Ignored.
        """
        print(HELP.rstrip())

    def switch(self, chat_id: int | None, title: str = ""):
        """Go to a saved chat, or with None to a new one (not saved until its first message).

        Args:
            chat_id: The chat, or None for a new one.
            title: The new chat's title.
        """
        self.chat_id = chat_id
        self.draft = {"title": title, "system_prompt": None}
        self.history.switch(chat_id)
        self.show_chat(last=2)

    def cmd_new(self, arg):
        """/new [title]: start a new chat.

        Args:
            arg: The text after the command name. The new chat's title.
        """
        self.switch(None, arg)

    def cmd_list(self, arg):
        """/list [n]: list recent chats.

        Args:
            arg: The text after the command name. How many to list; 20 if it isn't a number.
        """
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
        """Find a chat by number or by part of its title, saying so if there isn't exactly one.

        Args:
            arg: A chat number (with or without '#') or text in its title.

        Returns:
            The chat's row, or None.
        """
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
        """/open <id|title>: switch to another chat; without an argument, list chats.

        Args:
            arg: The text after the command name.
        """
        if not arg:
            return self.cmd_list("")
        chat = self.resolve_chat(arg)
        if chat:
            self.switch(chat["id"])

    def cmd_rename(self, arg):
        """/rename <title>: rename the current chat.

        Args:
            arg: The text after the command name. The new title.
        """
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
        """/title [text]: let the model title the chat, or set the title to text.

        Args:
            arg: The text after the command name.
        """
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
        """/delete [id|title]: delete a chat after asking (default: the current one).

        Args:
            arg: The text after the command name.
        """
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
        """/search <words>: find messages with all the words, in all chats.

        Args:
            arg: The text after the command name.
        """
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
        """/history [n]: show the current chat's last messages.

        Args:
            arg: The text after the command name. How many to show; 10 if it isn't a number.
        """
        if self.not_saved():
            return
        msgs = self.db.messages(self.chat_id)
        n = int(arg) if arg.isdigit() else 10
        self.print_messages(msgs[-n:])

    def cmd_system(self, arg):
        """/system [text|-|none]: show or set the current chat's system prompt.

        Args:
            arg: The text after the command name. Empty to show it; "-" for the
                config's; "none" for no system prompt.
        """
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
        """Let the user edit text in their editor.

        The editor is cfg.editor, $VISUAL or $EDITOR, else nano, vim or vi.

        Args:
            initial: The text to start from.
            suffix: The temporary file's extension, for the editor's syntax highlighting.

        Returns:
            The edited text, or None if the editor exited with an error.
        """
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
        """/edit [text]: compose a message in the editor and send it.

        Args:
            arg: The text after the command name. The text to start from.
        """
        text = self.editor(arg)
        if text and text.strip():
            print(cyan("you ") + dim(f"({len(text):,} chars from editor)"))
            self.send(text.rstrip())

    def cmd_retry(self, arg):
        """/retry: regenerate the last reply.

        Args:
            arg: The text after the command name. Ignored.
        """
        msgs = self.db.messages(self.chat_id)
        if msgs and msgs[-1]["role"] == "assistant":
            self.db.delete_message(msgs[-1]["id"])
            msgs = msgs[:-1]
        if not msgs or msgs[-1]["role"] != "user":
            print(dim("nothing to retry"))
            return
        self.generate()

    def cmd_undo(self, arg):
        """/undo: remove the last exchange; its text and attachments go back to the prompt.

        Args:
            arg: The text after the command name. Ignored.
        """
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

    def cmd_copy(self, arg):
        """/copy: put the last reply on the clipboard as the Markdown the model wrote.

        Args:
            arg: The text after the command name. Must be empty.
        """
        if arg:
            print(dim("usage: /copy"))
            return
        text = next((m["content"] for m in reversed(self.db.messages(self.chat_id))
                     if m["role"] == "assistant" and m["content"]), None)
        if text is None:
            print(dim("no reply to copy yet"))
            return
        # Cleaned as on screen: an escape sequence could end a terminal's bracketed paste
        # and run the rest of the text as commands.
        text = safe(text)
        try:
            copy_text(text)
        except ClipboardError as e:
            print(red(f"! {safe(str(e))}"))
            return
        print(dim(f"copied the last reply ({len(text):,} chars)"))

    def _add_pending(self, a: Attachment):
        """Queue an attachment for the next message.

        Args:
            a: The attachment.
        """
        if a.kind == "image" and self.client.vision() is False:
            print(yellow("! the server reports no vision support"))
        self.pending.append(a)
        print(dim(f"[attached {a.describe()} — sent with your next message]"))

    def cmd_file(self, arg):
        """/file <path>...: attach text, code or PDF files to the next message.

        Args:
            arg: The text after the command name. The paths, quoted as in a shell.
        """
        if not arg:
            print(dim("usage: /file <path> [path...]"))
            return
        for path in shlex.split(arg):
            try:
                self._add_pending(att.from_path(path))
            except AttachError as e:
                print(red(f"! {safe(str(e))}"))

    def cmd_image(self, arg):
        """/image [path]...: attach image files, or the clipboard image, to the next message.

        Args:
            arg: The text after the command name. The paths, quoted as in a shell;
                empty for the clipboard.
        """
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
        """/pending: list the attachments waiting for the next message.

        Args:
            arg: The text after the command name. Ignored.
        """
        if not self.pending:
            print(dim("no pending attachments"))
        for i, a in enumerate(self.pending, 1):
            print(f"  {i}. {a.describe()}")

    def cmd_drop(self, arg):
        """/drop: discard the pending attachments.

        Args:
            arg: The text after the command name. Ignored.
        """
        self.pending = []
        print(dim("pending attachments discarded"))

    def cmd_remember(self, arg):
        """/remember [-c] <text>: save a memory for every chat, or with -c for this chat only.

        Args:
            arg: The text after the command name.
        """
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
        """/memories [edit]: list the memories, or edit them in the editor.

        Args:
            arg: The text after the command name.
        """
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
        """Add, change or delete memories in the editor; deletions are confirmed first."""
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
        """/forget <id>...: delete memories by number.

        Args:
            arg: The text after the command name. The numbers, e.g. "3 7" or "#3,#7".
        """
        ids = [int(x.lstrip("#")) for x in arg.replace(",", " ").split() if x.lstrip("#").isdigit()]
        if not ids:
            print(dim("usage: /forget <id> [id...]   (see /memories)"))
        for i in ids:
            print(dim(f"forgot #{i}") if self.db.delete_memory(i) else red(f"no memory #{i}"))

    def cmd_distill(self, arg):
        """/distill: let the model suggest memories from the chat, saving the ones approved.

        Args:
            arg: The text after the command name. Ignored.
        """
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

    def cmd_context(self, arg):
        """/context [reset]: show context usage, or send the full history again.

        Args:
            arg: The text after the command name.
        """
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

    def cmd_compact(self, arg):
        """/compact: compact the current chat now, in the background.

        Args:
            arg: The text after the command name. Ignored.
        """
        if not self.db.message_count(self.chat_id):
            print(dim("nothing to compact yet"))
            return
        self.start_background(self.chat_id, "/compact")

    def _summary_coverage(self, chat) -> tuple[int, int]:
        """Count the messages the chat's summary covers.

        Args:
            chat: The chat's row.

        Returns:
            The messages covered, and the chat's total.
        """
        msgs = self.db.messages(self.chat_id)
        upto = chat["summary_upto_id"] or 0
        return sum(1 for m in msgs if m["id"] <= upto), len(msgs)

    def cmd_summary(self, arg):
        """/summary [edit|clear]: show, edit or remove the current chat's summary.

        Args:
            arg: The text after the command name.
        """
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
        """/review: go through the memory suggestions, saving, editing or discarding each.

        Args:
            arg: The text after the command name. Ignored.
        """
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
        """/export [fmt] [path]: export the current chat as markdown (default) or jsonl.

        Args:
            arg: The text after the command name.
        """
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
        """/info: show server, model, config and database details.

        Args:
            arg: The text after the command name. Ignored.
        """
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
        """/quit: leave amoeba.

        Args:
            arg: The text after the command name. Ignored.

        Raises:
            Quit: Always.
        """
        raise Quit
