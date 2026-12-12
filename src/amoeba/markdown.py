"""Streaming markdown → terminal (ANSI) renderer.

Model replies arrive a few characters at a time, so this works as a small state machine:
text goes out as soon as its meaning is known, and nothing already printed is rewritten.
Only a few characters are ever held back: the markers at the start of a line (until it is
clear whether it is a heading, bullet, quote, rule or code fence) and runs of '*' / '`'.

Handled: # headings, * - + bullets (•), numbered lists, > quotes, --- rules, ``` code
blocks, **bold**, *italic*, ***both***, `code`, and backslash escapes. Anything else
(tables, links) is printed as written.

Code blocks are syntax-highlighted with rich (Pygments), using the language named on the
opening fence, and printed a whole line at a time. Their lines are marked
(VERBATIM_START/END) so the Wrapper prints them at column 0, without margin or wrapping:
copying a code block from the terminal gives the code exactly, with no extra leading
spaces. Indentation the fence itself had (a code block inside a list item) is removed from
the code lines, as CommonMark does.

In code (blocks and `inline`), invisible and text-direction characters are shown as
markers like ⟨U+202E⟩: they could make code that is copied into a shell look different
from what it does. Elsewhere they are kept (emoji and some scripts need them).
"""

from __future__ import annotations

import io
import re
import shutil

from amoeba.wrap import VERBATIM_END, VERBATIM_START, safe

_PREFIX_CHARS = set(" \t#*-+>`_.)0123456789")
_HEADING = re.compile(r"(\s*)(#{1,6})\s+")
_BULLET = re.compile(r"(\s*)([*+-])\s+")
_NUMBER = re.compile(r"(\s*)(\d{1,3}[.)])\s+")
_QUOTE = re.compile(r"(\s*)>\s?")
_FENCE = re.compile(r"\s*```")
_RULE = re.compile(r"\s*([-*_])(\s*\1){2,}\s*")
_BULLETS = "•◦▪"
_ESCAPABLE = set("\\`*_{}[]()#+-.!|>~")
# Invisible or direction-changing characters: bidi marks, embeddings, overrides and
# isolates; zero-width and other invisible characters (incl. soft hyphen, Hangul fillers);
# Unicode tag characters (can carry hidden ASCII).
_HIDDEN = re.compile("[\u00ad\u061c\u115f\u1160\u180e\u200b-\u200f\u202a-\u202e"
                     "\u2060-\u2064\u2066-\u2069\u3164\ufeff\U000e0000-\U000e007f]")


def reveal(text: str) -> str:
    """Replace the invisible and direction-changing characters in code with visible markers.

    Args:
        text: The code.

    Returns:
        The code with each such character shown as ⟨U+XXXX⟩.
    """
    return _HIDDEN.sub(lambda m: f"⟨U+{ord(m.group()):04X}⟩", text)

RESET = "\x1b[0m"
DEFAULT_CODE_THEME = "monokai"


def _width() -> int:
    """Get the width for --- rules: the terminal's, at most 80 columns.

    Returns:
        The width in columns.
    """
    return min(shutil.get_terminal_size((80, 24)).columns, 80)


class CodeHighlighter:
    """Highlights a code block one finished line at a time.

    Each line is highlighted together with up to CONTEXT lines before it, so state that
    spans lines (multi-line strings and comments) is coloured correctly while the cost per
    line stays bounded.

    Attributes:
        lines: The block's lines so far.
        syntax: The rich Syntax used for highlighting, or None if rich isn't installed.
    """

    CONTEXT = 50

    _console = None

    def __init__(self, lang: str, theme: str = DEFAULT_CODE_THEME):
        """Create a highlighter for one code block.

        Args:
            lang: The language named on the opening fence; "" for plain text.
            theme: The Pygments style; DEFAULT_CODE_THEME if it is unknown.
        """
        self.lines: list[str] = []
        try:
            from rich.syntax import Syntax  # imported on first use: keeps startup fast
        except ImportError:                 # not installed: print the code uncoloured
            self.syntax = None
            return
        try:
            self.syntax = Syntax("", lang or "text", theme=theme, background_color="default")
        except Exception:                   # unknown theme name
            self.syntax = Syntax("", lang or "text", theme=DEFAULT_CODE_THEME,
                                 background_color="default")

    def line(self, text: str) -> str:
        """Highlight one more line of the block.

        Args:
            text: The line, without its newline.

        Returns:
            The line as ANSI text, without a newline; unchanged if it is blank or rich isn't
            installed.
        """
        self.lines.append(text)
        if not text.strip() or self.syntax is None:
            return text
        window = self.lines[-self.CONTEXT - 1:]
        highlighted = self.syntax.highlight("\n".join(window))
        return self._ansi(highlighted.split("\n", allow_blank=True)[len(window) - 1])

    def block(self, lines: list[str]) -> list[str]:
        """Highlight a whole block at once (one highlighting pass).

        Args:
            lines: The block's lines.

        Returns:
            The lines as ANSI text; blank lines unchanged.
        """
        if self.syntax is None:
            return lines
        highlighted = self.syntax.highlight("\n".join(lines)).split("\n", allow_blank=True)
        return [self._ansi(highlighted[i]) if text.strip() else text
                for i, text in enumerate(lines)]

    @classmethod
    def _ansi(cls, text) -> str:
        """Turn rich Text into ANSI codes for the terminal's colour depth.

        Args:
            text: The highlighted rich Text.

        Returns:
            The ANSI text.
        """
        from rich.console import Console
        if cls._console is None:
            # Colour depth is detected from the environment ($COLORTERM / $TERM).
            cls._console = Console(file=io.StringIO(), force_terminal=True, width=100_000)
        with cls._console.capture() as cap:
            cls._console.print(text, end="", soft_wrap=True, highlight=False)
        return cap.get()


class Renderer:
    """Render streamed Markdown as ANSI text for the terminal.

    Feed text with feed(); call finish() at the end. Both return ANSI text to print.

    whole=True (used by render()): the text is all there already, so each code block is
    highlighted in one pass when it closes instead of line by line.

    Attributes:
        width: The width of --- rules; None means the terminal's, at most 80.
        pending_code: With whole=True, the finished lines of the open code block.
        code_line: The code line being received.
        prefix: Characters held back at the start of a line until its kind is known.
        fence_line: True inside a ``` line, which is printed when it ends.
        fence_indent: The indentation of the opening fence, in columns.
        heading: The heading level of the current line; 0 if it isn't one.
        stars: The length of the pending run of '*'.
        prev: The last character of visible text, used to decide what a '*' means.
    """

    def __init__(self, width: int | None = None, code_theme: str = DEFAULT_CODE_THEME,
                 whole: bool = False):
        """Create a renderer.

        Args:
            width: The width of --- rules; the terminal's, at most 80, if None.
            code_theme: The Pygments style for code blocks.
            whole: Whether the whole text is fed at once, so code blocks are highlighted in
                one pass.
        """
        self.width = width
        self.code_theme = code_theme
        self.whole = whole
        self.pending_code: list[str] = []
        self.code_line: list[str] = []
        self.highlighter: CodeHighlighter | None = None
        self.out: list[str] = []
        self.line_start = True
        self.prefix = ""
        self.fence_line = False
        self.in_code_block = False
        self.fence_indent = 0
        self.heading = 0
        self.quote = False
        self.bold = self.italic = self.code = False
        self.stars = 0
        self.escape = False
        self.prev = " "
        self.cur_sgr = ""

    def _sgr(self) -> str:
        """Build the style codes for the current inline styles.

        Returns:
            The SGR escape codes, or "" for plain text.
        """
        codes = []
        if self.code:
            codes.append("36")
        if self.heading:
            codes += ["1", "35"]
        if self.bold:
            codes.append("1")
        if self.italic:
            codes.append("3")
        if self.quote:
            codes.append("2")
        return "".join(f"\x1b[{c}m" for c in dict.fromkeys(codes))

    def _emit(self, text: str):
        """Output visible text in the current style.

        Args:
            text: The text.
        """
        if not text:
            return
        sgr = self._sgr()
        if sgr != self.cur_sgr:
            self.out.append(RESET + sgr if self.cur_sgr else sgr)
            self.cur_sgr = sgr
        self.out.append(text)
        self.prev = text[-1]

    def _raw(self, text: str):
        """Output styling codes or decorations, outside the current style.

        Args:
            text: What to output.
        """
        if self.cur_sgr:
            self.out.append(RESET)
            self.cur_sgr = ""
        self.out.append(text)

    def _fence(self):
        """Print a finished ``` line (dimmed, as written).

        An opening fence starts highlighting in its language; a closing one prints the block
        held back with whole=True.
        """
        p, self.prefix, self.fence_line = self.prefix, "", False
        if self.in_code_block:
            self.fence_indent = len(p) - len(p.lstrip(" "))
            lang = p.strip().lstrip("`").strip().split(" ")[0]
            self.highlighter = CodeHighlighter(lang, self.code_theme)
        else:
            self._flush_code(newline=True)
        self._raw("\x1b[2m" + p.strip() + RESET)

    def _end_code_line(self):
        """Print the finished code line, highlighted, for the Wrapper to leave as is.

        With whole=True it is held back until the block closes.
        """
        text, self.code_line = reveal("".join(self.code_line)), []
        if self.whole:
            self.pending_code.append(text)
        else:
            self._raw(VERBATIM_START + self.highlighter.line(text) + RESET + VERBATIM_END)

    def _flush_code(self, newline: bool):
        """Print the code lines held back with whole=True, highlighted in one pass.

        Args:
            newline: Whether to end the block with a newline.
        """
        if self.pending_code:
            lines, self.pending_code = self.highlighter.block(self.pending_code), []
            self._raw("\n".join(VERBATIM_START + l + RESET + VERBATIM_END for l in lines)
                      + ("\n" if newline else ""))

    def _take(self) -> str:
        """Take what has been rendered so far.

        Returns:
            The ANSI text, which is then cleared.
        """
        s = "".join(self.out)
        self.out.clear()
        return s

    def feed(self, text: str) -> str:
        """Render more text.

        Args:
            text: The next piece of the Markdown; control characters are removed.

        Returns:
            The ANSI text that can be printed now.
        """
        for ch in safe(text):               # the text is untrusted: no control characters
            self._char(ch)
        return self._take()

    def finish(self) -> str:
        """Render whatever is still held back at the end of the text.

        Returns:
            The rest of the ANSI text, ending with a style reset.
        """
        if self.fence_line:
            self._fence()
        elif self.prefix:
            self._end_prefix(final=True)
        if self.in_code_block:
            cut_short = not self.line_start
            if cut_short:
                self._end_code_line()
            self._flush_code(newline=not cut_short)
        self._flush_stars(None)
        self._raw("")
        return self._take()

    def _char(self, ch: str):
        """Take one character of input.

        Args:
            ch: The character.
        """
        if self.fence_line:
            if ch == "\n":
                self._fence()
                self._newline(code_line=False)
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
                self._end_prefix()
                self._inline(ch)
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
        """Decide what the held-back start of the line was, then print it.

        Args:
            final: Whether the line ends here, so the prefix is the whole line (needed to
                recognise a --- rule).
        """
        p, self.prefix = self.prefix, ""
        self.line_start = False
        if self.in_code_block:
            n = min(len(p) - len(p.lstrip(" ")), self.fence_indent)
            self.code_line.append(p[n:])
            return
        if final and p and _RULE.fullmatch(p):
            self._raw("\x1b[2m" + "─" * min(self.width or _width(), 80) + RESET)
            return
        if m := _HEADING.match(p):
            self.heading = len(m.group(2))
            p = p[m.end():]
        elif m := _BULLET.match(p):
            level = (len(m.group(1).expandtabs(4)) + 2) // 4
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

    def _newline(self, code_line: bool = True):
        """End the current line.

        Args:
            code_line: Whether, in a code block, the line just ended is a code line (False for
                a fence line).
        """
        # Inline styles don't carry over to the next line (an unclosed '**' would
        # otherwise turn the rest of the reply bold).
        self.heading = 0
        self.quote = self.bold = self.italic = self.code = False
        self.escape = False
        if self.in_code_block and code_line:
            self._end_code_line()
            if self.whole:
                self.line_start, self.prev = True, " "
                return                      # its newline is printed with the block
        self._raw("\n")
        self.line_start = True
        self.prev = " "

    def _inline(self, ch: str):
        """Take one character of a line's text, handling code spans, escapes and '*'.

        Args:
            ch: The character.
        """
        if self.in_code_block:
            self.code_line.append(ch)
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
                self._emit(reveal(ch))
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
        """Resolve a run of '*' now that the next character is known.

        Args:
            nxt: The character after the run; None at the end of a line.
        """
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


def render(text: str, width: int | None = None, code_theme: str = DEFAULT_CODE_THEME) -> str:
    """Render a whole Markdown text at once.

    Args:
        text: The Markdown.
        width: The width of --- rules; the terminal's, at most 80, if None.
        code_theme: The Pygments style for code blocks.

    Returns:
        The ANSI text.
    """
    r = Renderer(width, code_theme, whole=True)
    return r.feed(text) + r.finish()
