"""Streaming markdown → terminal (ANSI) renderer.

Model replies arrive a few characters at a time, so this works as a small state machine:
text goes out as soon as its meaning is known, and nothing already printed is rewritten.
Only a few characters are ever held back: the markers at the start of a line (until it is
clear whether it is a heading, bullet, quote, rule or code fence) and runs of '*' / '`'.

Handled: # headings, * - + bullets (•), numbered lists, > quotes, --- rules, ``` code
blocks, **bold**, *italic*, ***both***, `code`, and backslash escapes. Anything else
(tables, links) is printed as written.
"""

from __future__ import annotations

import re
import shutil

_PREFIX_CHARS = set(" \t#*-+>`_.)0123456789")
_HEADING = re.compile(r"(\s*)(#{1,6})\s+")
_BULLET = re.compile(r"(\s*)([*+-])\s+")
_NUMBER = re.compile(r"(\s*)(\d{1,3}[.)])\s+")
_QUOTE = re.compile(r"(\s*)>\s?")
_FENCE = re.compile(r"\s*```")
_RULE = re.compile(r"\s*([-*_])(\s*\1){2,}\s*")
_BULLETS = "•◦▪"
_ESCAPABLE = set("\\`*_{}[]()#+-.!|>~")

RESET = "\x1b[0m"


def _width() -> int:
    return min(shutil.get_terminal_size((80, 24)).columns, 80)


class Renderer:
    """Feed text with feed(); call finish() at the end. Both return ANSI text to print."""

    def __init__(self, width: int | None = None):
        self.width = width          # for --- rules (default: the terminal, at most 80)
        self.out: list[str] = []
        self.line_start = True
        self.prefix = ""            # held-back characters at the start of a line
        self.fence_line = False     # inside a ``` line (printed when it ends)
        self.in_code_block = False
        self.heading = 0            # heading level of the current line
        self.quote = False
        self.bold = self.italic = self.code = False
        self.stars = 0              # pending run of '*'
        self.escape = False
        self.prev = " "             # last character of visible text (for '*' rules)
        self.cur_sgr = ""

    # -- output helpers ------------------------------------------------------------------
    def _sgr(self) -> str:
        codes = []
        if self.in_code_block or self.code:
            codes.append("36")                      # cyan
        if self.heading:
            codes += ["1", "35"]                    # bold magenta
        if self.bold:
            codes.append("1")
        if self.italic:
            codes.append("3")
        if self.quote:
            codes.append("2")
        return "".join(f"\x1b[{c}m" for c in dict.fromkeys(codes))

    def _emit(self, text: str):
        if not text:
            return
        sgr = self._sgr()
        if sgr != self.cur_sgr:
            self.out.append(RESET + sgr if self.cur_sgr else sgr)
            self.cur_sgr = sgr
        self.out.append(text)
        self.prev = text[-1]

    def _raw(self, text: str):
        """Styling codes / decorations, outside the current style."""
        if self.cur_sgr:
            self.out.append(RESET)
            self.cur_sgr = ""
        self.out.append(text)

    def _take(self) -> str:
        s = "".join(self.out)
        self.out.clear()
        return s

    # -- public ----------------------------------------------------------------------
    def feed(self, text: str) -> str:
        for ch in text:
            self._char(ch)
        return self._take()

    def finish(self) -> str:
        if self.fence_line:
            self._raw("\x1b[2m" + self.prefix.strip() + RESET)
            self.prefix, self.fence_line = "", False
        elif self.prefix:
            self._end_prefix(final=True)
        self._flush_stars(None)
        self._raw("")
        return self._take()

    # -- line structure --------------------------------------------------------------
    def _char(self, ch: str):
        if self.fence_line:
            if ch == "\n":
                self._raw("\x1b[2m" + self.prefix.strip() + RESET)
                self.prefix, self.fence_line = "", False
                self._newline()
            else:
                self.prefix += ch
            return
        if self.line_start:
            if ch == "\n":
                self._end_prefix(final=True)
                self._newline()
                return
            if self.in_code_block:
                # Only a closing fence matters here.
                if ch in " \t`" and len(self.prefix) < 16:
                    self.prefix += ch
                    if _FENCE.fullmatch(self.prefix):
                        self.in_code_block = False
                        self.fence_line = True
                    return
                self.line_start = False
                self._emit(self.prefix)
                self.prefix = ""
                self._emit(ch)
                return
            if ch in _PREFIX_CHARS and len(self.prefix) < 16:
                self.prefix += ch
                if _FENCE.fullmatch(self.prefix):
                    self.in_code_block = True
                    self.fence_line = True
                return
            self._end_prefix()
        if ch == "\n":
            self._flush_stars(None)
            self._newline()
            return
        self._inline(ch)

    def _end_prefix(self, final: bool = False):
        """Decide what the held-back start of the line was, then print it."""
        p, self.prefix = self.prefix, ""
        self.line_start = False
        if final and p and _RULE.fullmatch(p):
            self._raw("\x1b[2m" + "─" * min(self.width or _width(), 80) + RESET)
            return
        if m := _HEADING.match(p):
            self.heading = len(m.group(2))
            p = p[m.end():]
        elif m := _BULLET.match(p):
            level = (len(m.group(1).expandtabs(4)) + 2) // 4   # 2-4 spaces = level 1
            self._raw(m.group(1) + "\x1b[2m" + _BULLETS[min(level, 2)] + RESET + " ")
            p = p[m.end():]
        elif m := _NUMBER.match(p):
            self._raw(m.group(1) + "\x1b[1m" + m.group(2) + RESET + " ")
            p = p[m.end():]
        elif m := _QUOTE.match(p):
            self._raw(m.group(1) + "\x1b[2m│ " + RESET)
            self.quote = True
            p = p[m.end():]
        for ch in p:
            self._inline(ch)

    def _newline(self):
        # Inline styles don't carry over to the next line (an unclosed '**' would
        # otherwise turn the rest of the reply bold).
        self.heading = 0
        self.quote = self.bold = self.italic = self.code = False
        self.escape = False
        self._raw("\n")
        self.line_start = True
        self.prev = " "

    # -- inline ------------------------------------------------------------------------
    def _inline(self, ch: str):
        if self.in_code_block:
            self._emit(ch)
            return
        if self.escape:
            self.escape = False
            # Only markdown punctuation is escaped; keep the backslash in C:\Users etc.
            self._emit(ch if ch in _ESCAPABLE else "\\" + ch)
            return
        if self.code:
            if ch == "`":
                self.code = False
                self.prev = "`"
            else:
                self._emit(ch)
            return
        if ch == "*":
            self.stars += 1
            return
        self._flush_stars(ch)
        if ch == "\\":
            self.escape = True
        elif ch == "`":
            self.code = True
        else:
            self._emit(ch)

    def _flush_stars(self, nxt: str | None):
        """Resolve a run of '*' now that the next character (None = end of line) is known."""
        n, self.stars = self.stars, 0
        if not n:
            return
        after_space = nxt is None or nxt.isspace()
        before_space = self.prev.isspace()
        opening = not after_space and (before_space or not self.prev.isalnum())
        closing = not before_space
        if n >= 3 and (opening or closing):
            if self.bold and self.italic and closing:
                self.bold = self.italic = False
            elif opening:
                self.bold = self.italic = True
            else:
                self._emit("*" * n)
            return
        if n == 2 and (self.bold and closing or not self.bold and opening):
            self.bold = not self.bold
            return
        if n == 1 and (self.italic and closing or not self.italic and opening):
            self.italic = not self.italic
            return
        self._emit("*" * n)


def render(text: str, width: int | None = None) -> str:
    r = Renderer(width)
    return r.feed(text) + r.finish()
