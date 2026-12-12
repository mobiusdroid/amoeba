"""Word wrapping, so words that reach the right edge move to the next line whole.

Terminals (and prompt_toolkit's input box) wrap at the last column, cutting words in two.

- Wrapper: streaming, ANSI-aware wrapper for printed text (replies, reasoning, history).
  It holds back only the word being typed out and the spaces before it.
- WordWrapProcessor: prompt_toolkit input processor that pads the input display so a
  word that would not fit on the current row starts on the next one. The text you type
  is not changed; only how it is displayed.

Words longer than a whole line are broken into line-wide pieces.

Text between VERBATIM_START and VERBATIM_END (code-block lines from the markdown
renderer) is printed as is, at column 0: no margin, no wrapping. Long lines are left to
the terminal, which joins its own wrapped rows again when they are copied.
"""

from __future__ import annotations

import re
import shutil
from datetime import datetime
from typing import Callable

from prompt_toolkit.layout.utils import explode_text_fragments
from prompt_toolkit.layout.processors import Processor, Transformation, TransformationInput
from prompt_toolkit.utils import get_cwidth

# Control characters other than tab and newline: C0, DEL and C1. In text from the model,
# the server or an import they are never wanted, and printed as is they would let that text
# drive the terminal (set the clipboard with OSC 52, fake links, clear the screen, ...).
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

# Characters that reorder the text after them: bidi embeddings and overrides (U+202A-202E)
# and isolates (U+2066-2069). An override makes "exe.txt" display as "txt.exe", and an
# unclosed one rearranges the rest of the line, including what amoeba prints after it. They
# are shown as visible ⟨U+202E⟩ markers, as in code blocks. Marks like U+200E/U+200F stay:
# right-to-left text uses them and they can't reverse letters.
_DIRECTION = re.compile("[\u202a-\u202e\u2066-\u2069]")


def when(ts) -> str:
    """Format a stored time as shown in lists and history.

    Args:
        ts: A Unix timestamp, or any stored value.

    Returns:
        The time as "YYYY-MM-DD HH:MM", or "?" if it can't be shown as a date (a bad value
        must not stop the list or the chat from showing).
    """
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except (ValueError, OverflowError, OSError, TypeError):
        return "?"


def safe(text) -> str:
    """Make untrusted text safe to print.

    Control characters are removed, and characters that change the text direction are shown
    as visible markers.

    Args:
        text: The text; None and "" give "".

    Returns:
        The cleaned text.
    """
    if not text:
        return text or ""
    return _DIRECTION.sub(lambda m: f"⟨U+{ord(m.group()):04X}⟩", _CONTROL.sub("", text))


# Markers around verbatim text (never printed). SO/SI are not used by anything else here.
VERBATIM_START = "\x0e"
VERBATIM_END = "\x0f"

# Start of a line the renderer decorated: indentation, then a bullet, number or quote bar.
_HANG = re.compile(r"( *)([•◦▪] |\d{1,3}[.)] |│ )?")


def _columns() -> int:
    """Get the terminal's width, at least 20 columns (80 if it can't be found).

    Returns:
        The width in columns.
    """
    return max(shutil.get_terminal_size((80, 24)).columns, 20)


class Wrapper:
    """Word-wrap streamed text so words that reach the right edge move to the next line whole.

    feed() text (may contain ANSI style codes); it returns what can be printed now. Call
    finish() at the end for whatever is still held back.

    Attributes:
        width: The width available for text, inside the margins.
        bol: True while nothing is printed on the current line yet, not even the margin.
        col: The visible column on the current line.
        head: The first visible characters of the line, used to indent wrapped lines.
        word: The current word, as characters and style codes.
        space: The spaces (and style codes) before the current word.
        esc: A partial escape sequence, or None.
        verbatim: True between VERBATIM_START and VERBATIM_END.
    """

    def __init__(self, width: int | None = None, margin: int = 0):
        """Create a wrapper.

        Args:
            width: The total line width; the terminal's if None.
            margin: Blank columns kept on both the left and the right, inside that width.
        """
        self.fixed_width = width
        self.margin = max(margin, 0)
        self.width = self._text_width()
        self.bol = True
        self.col = 0
        self.head = ""
        self.word: list[str] = []
        self.word_w = 0
        self.space: list[str] = []
        self.space_w = 0
        self.esc: str | None = None
        self.verbatim = False
        self.out: list[str] = []

    def feed(self, text: str) -> str:
        """Wrap more text.

        Args:
            text: The text, which may contain ANSI style codes and verbatim markers.

        Returns:
            What can be printed now; the word still being received is held back.
        """
        for ch in text:
            self._char(ch)
        s = "".join(self.out)
        self.out.clear()
        return s

    def finish(self) -> str:
        """Flush whatever is still held back at the end of the text.

        Returns:
            The rest of the wrapped text.
        """
        if self.esc:
            self._code(self.esc)
            self.esc = None
        self._end_word()
        self.out += self.space
        self.space, self.space_w = [], 0
        s = "".join(self.out)
        self.out.clear()
        return s

    def _text_width(self) -> int:
        """Work out the text width and the margin padding for the current terminal width.

        The margin shrinks so that at least 20 columns are left for text. Sets pad.

        Returns:
            The width available for text.
        """
        total = self.fixed_width or _columns()
        margin = min(self.margin, max((total - 20) // 2, 0))
        self.pad = " " * margin
        return total - 2 * margin

    def _code(self, code: str):
        """Hold zero-width text (style codes) in order with the text around it.

        Args:
            code: The style code or control character.
        """
        (self.word if self.word else self.space).append(code)

    def _char(self, ch: str):
        """Take one character of input.

        Args:
            ch: The character.
        """
        if self.verbatim:
            if ch == VERBATIM_END:
                self.verbatim = False
            else:
                self.out.append(ch)
                if ch == "\n":
                    self.col, self.head, self.bol = 0, "", True
                    self.width = self._text_width()
            return
        if ch == VERBATIM_START:
            self._end_word()
            self.out += self.space              # style codes; a verbatim line starts the line
            self.space, self.space_w = [], 0
            self.verbatim = True
            return
        if ch == VERBATIM_END:
            return
        if self.esc is not None:
            self.esc += ch
            # CSI (ESC [ ... final byte 0x40-0x7e); anything else is ESC + one char.
            if (self.esc[1] != "[" and len(self.esc) == 2) or \
               (len(self.esc) > 2 and "\x40" <= ch <= "\x7e"):
                self._code(self.esc)
                self.esc = None
            return
        if ch == "\x1b":
            self.esc = ch
        elif ch == "\n":
            self._end_word()
            # Trailing spaces are dropped (they could spill onto a line of their own).
            self.out += [s for s in self.space if s.startswith("\x1b")]
            self.out.append("\n")
            self.space, self.space_w = [], 0
            self.col, self.head, self.bol = 0, "", True
            self.width = self._text_width()
        elif ch == " " or ch == "\t":
            self._end_word()
            self.space.append(ch)
            self.space_w += 8 - (self.col + self.space_w) % 8 if ch == "\t" else 1
        elif ch == "\r" or ord(ch) < 32:
            self._code(ch)
        else:
            w = max(get_cwidth(ch), 0)
            if self.word and self.word_w + w > self.width:
                self._end_word()
            self.word.append(ch)
            self.word_w += w

    def _indent(self) -> tuple[str, int]:
        """Work out the hanging indent for a wrapped line from the start of the current line.

        A bullet or number is replaced by spaces, so wrapped lines line up with its text; a
        quote bar is repeated.

        Returns:
            The indent and its width; nothing if it would take more than half the width.
        """
        m = _HANG.match(self.head)
        spaces, mark = m.group(1), m.group(2) or ""
        indent = spaces + ("│ " if mark == "│ " else " " * len(mark))
        return (indent, len(indent)) if len(indent) <= self.width // 2 else ("", 0)

    def _end_word(self):
        """Output the current word with the spaces before it, moving it to a new line if it
        doesn't fit.
        """
        if not self.word:
            return
        end = self.col + self.space_w + self.word_w
        wrap = end > self.width and self.col
        indent, indent_w = self._indent() if wrap else ("", 0)
        if wrap and indent_w + self.word_w <= self.width:
            self.out += [s for s in self.space if s.startswith("\x1b")]
            self.out += ["\n", self.pad, indent] + self.word
            self.col = indent_w + self.word_w
        else:
            if self.bol:
                self.out.append(self.pad)
            self.out += self.space + self.word
            if len(self.head) < 24:
                self.head += "".join(c for c in self.space + self.word if not c.startswith("\x1b"))
            # Past the edge the terminal wrapped it; carry on from where it ended up.
            self.col = end if end <= self.width else (end % self.width or self.width)
        self.word, self.word_w = [], 0
        self.space, self.space_w = [], 0
        self.bol = False


def wrap(text: str, width: int | None = None, margin: int = 0) -> str:
    """Word-wrap a whole text.

    Args:
        text: The text, which may contain ANSI style codes.
        width: The total line width; the terminal's if None.
        margin: Blank columns kept on both the left and the right.

    Returns:
        The wrapped text.
    """
    w = Wrapper(width, margin)
    return w.feed(text) + w.finish()


class WordWrapProcessor(Processor):
    """Input processor: a word that doesn't fit at the end of a row starts the next row.

    Attributes:
        prefix_width: Returns the width of the prompt (and of the continuation prefix,
            which PromptSession makes the same width) that takes up the start of every row.
    """

    def __init__(self, prefix_width: Callable[[], int]):
        """Create the processor.

        Args:
            prefix_width: Returns the width of the prompt at the start of every row.
        """
        self.prefix_width = prefix_width

    def apply_transformation(self, ti: TransformationInput) -> Transformation:
        """Pad the displayed input so words that don't fit move to the next row whole.

        Args:
            ti: The input line's fragments and the window's width.

        Returns:
            The padded fragments, with mappings between input and display positions; the
            fragments unchanged if nothing needs padding or the window is too narrow.
        """
        cap = ti.width - self.prefix_width()
        if cap < 10:
            return Transformation(ti.fragments)
        chars = explode_text_fragments(ti.fragments)
        out = []
        pads: list[tuple[int, int]] = []
        x = 0
        for i, frag in enumerate(chars):
            style, ch = frag[0], frag[1]
            if "[ZeroWidthEscape]" in style:
                out.append(frag)
                continue
            if not ch.isspace() and (i == 0 or chars[i - 1][1].isspace()):
                j, word_w = i, 0
                while j < len(chars) and not chars[j][1].isspace():
                    if "[ZeroWidthEscape]" not in chars[j][0]:
                        word_w += get_cwidth(chars[j][1])
                    j += 1
                if x and x + word_w > cap and word_w <= cap:
                    out.append(("", " " * (cap - x)))
                    pads.append((i, cap - x))
                    x = 0
            w = get_cwidth(ch)
            if x + w > cap:
                x = 0
            x += w
            out.append(frag)
        if not pads:
            return Transformation(ti.fragments)

        def source_to_display(i: int) -> int:
            """Map a position in the input to its position on screen.

            Args:
                i: The position in the input.

            Returns:
                The position in the padded display.
            """
            return i + sum(n for pos, n in pads if pos <= i)

        def display_to_source(d: int) -> int:
            """Map a position on screen to its position in the input.

            Args:
                d: The position in the padded display.

            Returns:
                The position in the input; a position in padding maps to the word after it.
            """
            shift = 0
            for pos, n in pads:
                start = pos + shift
                if d < start:
                    break
                if d < start + n:
                    return pos
                shift += n
            return d - shift

        return Transformation(out, source_to_display, display_to_source)
