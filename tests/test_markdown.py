"""Streaming markdown renderer."""

from __future__ import annotations

import random
import re

import pytest

from amoeba.markdown import Renderer, render
from amoeba.wrap import VERBATIM_END, VERBATIM_START, wrap

ANSI = re.compile(r"\x1b\[[0-9;]*[mK]|[\x0e\x0f]")
BOLD, ITALIC, CYAN, DIM, HEADING = "\x1b[1m", "\x1b[3m", "\x1b[36m", "\x1b[2m", "\x1b[1m\x1b[35m"

SAMPLE = r"""### The Analysis

**1. The "Nonsensical" Elements (High Entropy):**
You mentioned *both* of you do it. 2 * 3 * 4 = 24, and 5*3 stays.
*   **Verdict:** This is not "offensive." It is a signal of **trust**.
    *   nested bullet with `inline code` here
- dash bullet
1. first numbered
2024 was a year; 3.5 GHz is fine.
> a quoted line with **bold**
---
***Note: bold italic*** and \*escaped\* and C:\Users\me
```python
def f(x):  # **not bold**
    return x * 2
```
Unclosed **bold at end of line
next line is normal
| a | b |
|---|---|"""


def plain(s: str) -> str:
    """Remove style codes and verbatim markers from rendered text.

    Args:
        s: The rendered text.

    Returns:
        The visible text.
    """
    return ANSI.sub("", s)


def styled_spans(s: str, code: str) -> list[str]:
    """Text printed right after a given style code, up to the next reset.

    Args:
        s: The rendered text.
        code: The style code.

    Returns:
        The text after each occurrence of the code.
    """
    return re.findall(re.escape(code) + r"(?:\x1b\[[0-9;]*m)*([^\x1b]*)", s)


@pytest.mark.parametrize("seed", range(50))
def test_streaming_matches_whole_render(seed):
    """Streaming in random pieces gives exactly what rendering the whole text gives."""
    rng = random.Random(seed)
    r, out, i = Renderer(), [], 0
    while i < len(SAMPLE):
        n = rng.randint(1, 8)
        out.append(r.feed(SAMPLE[i:i + n]))
        i += n
    out.append(r.finish())
    assert "".join(out) == render(SAMPLE)


def test_one_character_at_a_time():
    """Streaming one character at a time gives exactly the whole render."""
    r = Renderer()
    assert "".join(r.feed(c) for c in SAMPLE) + r.finish() == render(SAMPLE)


def test_visible_text():
    """Each Markdown feature shows the expected visible text."""
    lines = plain(render(SAMPLE)).split("\n")
    assert lines[0] == "The Analysis"
    assert lines[2] == '1. The "Nonsensical" Elements (High Entropy):'
    assert lines[3] == "You mentioned both of you do it. 2 * 3 * 4 = 24, and 5*3 stays."
    assert lines[4] == '• Verdict: This is not "offensive." It is a signal of trust.'
    assert lines[5] == "    ◦ nested bullet with inline code here"
    assert lines[6] == "• dash bullet"
    assert lines[7] == "1. first numbered"
    assert lines[8] == "2024 was a year; 3.5 GHz is fine."
    assert lines[9] == "│ a quoted line with bold"
    assert set(lines[10]) == {"─"}
    assert lines[11] == r"Note: bold italic and *escaped* and C:\Users\me"
    assert lines[12:16] == ["```python", "def f(x):  # **not bold**", "    return x * 2", "```"]
    assert lines[16] == "Unclosed bold at end of line"
    assert lines[17] == "next line is normal"
    assert lines[18:] == ["| a | b |", "|---|---|"]


def test_styles():
    """Bold, italic and inline code get their styles."""
    out = render("**bold** and *it* and `code`")
    assert styled_spans(out, BOLD) == ["bold"]
    assert styled_spans(out, ITALIC) == ["it"]
    assert styled_spans(out, CYAN) == ["code"]


def test_heading_is_bold_magenta_without_hashes():
    """Headings are bold magenta, without their # marks."""
    out = render("## Title here")
    assert plain(out) == "Title here"
    assert out.startswith(HEADING)


def test_bold_italic_together():
    """***text*** is bold and italic."""
    out = render("***both***")
    assert plain(out) == "both"
    assert BOLD in out and ITALIC in out


def test_unclosed_bold_stops_at_end_of_line():
    """Unclosed bold ends at the end of the line."""
    out = render("**open\nplain")
    second = out.split("\n")[1]
    assert BOLD not in second and plain(second) == "plain"


def test_styles_are_reset_at_the_end():
    """Styles are reset at the end of the text, whatever is left open."""
    for text in ("**open", "`code", "```\ncode", "### head", "> quote"):
        out = render(text)
        out = out.removesuffix(VERBATIM_END)
        assert out.endswith("\x1b[0m") or "\x1b[" not in out, text


@pytest.mark.parametrize("text, shown", [
    ("2 * 3 = 6", "2 * 3 = 6"),
    ("5*3", "5*3"),
    ("a * b * c", "a * b * c"),
    ("price: $5 * 2", "price: $5 * 2"),
    ("x ** 2", "x ** 2"),
    ("**", "**"),
    ("*", "*"),
    ("* ", "• "),                      # an empty bullet
])
def test_lone_asterisks_stay_visible(text, shown):
    """Asterisks that aren't emphasis stay visible."""
    assert plain(render(text)) == shown


def test_math_stars_between_words():
    """Multiplication stars between words stay visible."""
    assert plain(render("2 * 3 * 4")) == "2 * 3 * 4"
    assert plain(render("5*3 and 6*7")) == "5*3 and 6*7"


def test_escapes():
    """Backslash escapes work for Markdown punctuation and are kept elsewhere."""
    assert plain(render(r"\*not italic\*")) == "*not italic*"
    assert plain(render(r"C:\Users\name")) == r"C:\Users\name"
    assert plain(render(r"a \\ b")) == "a \\ b"


def test_code_block_contents_are_untouched():
    """Markdown inside code blocks isn't rendered."""
    text = "```\n# not a heading\n* not a bullet\n**not bold**\n```"
    lines = plain(render(text)).split("\n")
    assert lines == ["```", "# not a heading", "* not a bullet", "**not bold**", "```"]


def test_indented_closing_fence():
    """An indented closing fence ends the code block."""
    out = plain(render("```\ncode\n  ```\nafter **b**"))
    assert out.split("\n")[-1] == "after b"


def test_bullet_levels():
    """Nested bullets get different bullet characters per level."""
    lines = plain(render("* a\n  * b\n    * c\n        * d")).split("\n")
    assert [l.strip()[0] for l in lines] == ["•", "◦", "◦", "▪"]


def test_numbers_that_are_not_lists():
    """Numbers that start a line but aren't list items are shown as written."""
    assert plain(render("3.5 GHz")) == "3.5 GHz"
    assert plain(render("2024 was")) == "2024 was"
    assert plain(render("10) item")).startswith("10) item")


def test_rules():
    """---, *** and ___ lines become rules."""
    for text in ("---", "***", "___", "- - -"):
        assert set(plain(render(text))) == {"─"}, text
    assert plain(render("--")) == "--"


def test_horizontal_rule_needs_whole_line():
    """A rule must be the whole line."""
    assert plain(render("--- not a rule")) == "--- not a rule"


def test_tables_and_links_pass_through():
    """Tables and links are printed as written."""
    text = "| a | b |\n[link](http://x.y)"
    assert plain(render(text)) == text


def test_empty_and_blank_lines():
    """Empty text and blank lines are kept."""
    assert render("") == ""
    assert plain(render("a\n\nb")) == "a\n\nb"


def test_finish_after_partial_fence_line():
    """A fence line cut short is printed at the end."""
    r = Renderer()
    out = r.feed("```pyth") + r.finish()
    assert plain(out) == "```pyth"


CODE = "Try this:\n\n```python\ndef f(x):\n\n    return x\n```\nDone."


def test_code_lines_are_marked_and_highlighted():
    """Code lines are highlighted and marked verbatim; text and fences aren't."""
    out = render(CODE).split("\n")
    for row in out[3:6]:                   # the code and the blank line inside it
        assert row.startswith(VERBATIM_START) and row.endswith("\x1b[0m" + VERBATIM_END)
    assert out[3] != VERBATIM_START + "def f(x):" + "\x1b[0m" + VERBATIM_END   # coloured
    for row in (out[0], out[2], out[6], out[7]):                       # text and fences
        assert VERBATIM_START not in row


def test_multiline_string_is_highlighted_as_a_string():
    """A line inside a multi-line string is highlighted as part of the string."""
    out = render('```python\nx = """a\nreturn b"""\n```').split("\n")
    plain_return = render("```python\nreturn b\n```").split("\n")[1]
    assert plain(out[2]) == 'return b"""'
    keyword = re.match(VERBATIM_START + r"(\x1b\[[0-9;]*m)", plain_return).group(1)
    assert not out[2].startswith(VERBATIM_START + keyword)   # not coloured as a keyword


def test_unknown_language_and_theme_still_print_the_code():
    """An unknown language or theme still prints the code."""
    out = render("```nosuchlang\nhello world\n```", code_theme="nosuchtheme")
    assert plain(out).split("\n") == ["```nosuchlang", "hello world", "```"]


def test_code_line_cut_short_is_printed():
    """A code line cut short is printed at the end."""
    r = Renderer()
    out = r.feed("```sh\nls -") + r.finish()
    assert plain(out).split("\n") == ["```sh", "ls -"]


def test_code_has_no_margin_or_wrapping():
    """Code lines get no margin or wrapping; text around them does."""
    long = "x = " + "1 + " * 40 + "1"
    out = plain(wrap(render(CODE.replace("return x", long)), 40, margin=3)).split("\n")
    assert out[0] == "   Try this:"
    assert out[2] == "   ```python"
    assert out[3:6] == ["def f(x):", "", "    " + long]
    assert out[-1] == "   Done."


def test_code_inside_list_loses_the_fence_indent():
    """Code in a list item loses the fence's indentation and keeps its own."""
    text = "1. step\n   ```sh\n   ls -l\n     cd x\n   ```\nafter"
    lines = plain(render(text)).split("\n")
    assert lines[1:5] == ["```sh", "ls -l", "  cd x", "```"]
    assert lines[5] == "after"


@pytest.mark.parametrize("text", [
    "a\n```python\nx = 1\n\n  y = '''s\nt'''\n```\nb",
    "```sh\nls\n",                         # block never closed
    "```sh\nls -",                         # line cut short
])
def test_code_streamed_matches_whole(text):
    """Streamed code blocks match the whole render, even unclosed or cut short."""
    r = Renderer()
    assert "".join(r.feed(c) for c in text) + r.finish() == render(text)


def test_code_still_prints_without_rich(monkeypatch):
    """Code still prints, uncoloured, without rich installed."""
    import sys
    monkeypatch.setitem(sys.modules, "rich.syntax", None)   # makes the import fail
    text = "```python\nx = 1\n```"
    assert plain(render(text)) == text
    r = Renderer()
    assert plain(r.feed(text) + r.finish()) == text
