"""Word wrapping of printed text and of the input box."""

from __future__ import annotations

import random
import re

import pytest
from prompt_toolkit.document import Document
from prompt_toolkit.layout.processors import TransformationInput

from amoeba.markdown import render
from amoeba.wrap import WordWrapProcessor, Wrapper, wrap

ANSI = re.compile(r"\x1b\[[0-9;]*m")

TEXT = ("The quick brown fox jumps over the lazy doggy and keeps running through "
        "the field until the sun goes down behind the hills.")


def lines(s: str) -> list[str]:
    """Split wrapped text into lines, without style codes.

    Args:
        s: The wrapped text.

    Returns:
        The lines.
    """
    return ANSI.sub("", s).split("\n")


def test_words_are_not_cut():
    """Words are never cut, and lines don't start or end with spaces."""
    out = lines(wrap(TEXT, 20))
    assert all(len(l) <= 20 for l in out)
    assert " ".join(out).split() == TEXT.split()
    for l in out:
        assert not l.startswith(" ") and not l.endswith(" ")


def test_short_text_unchanged():
    """Text that fits is unchanged."""
    assert wrap("hello there\nsecond line", 40) == "hello there\nsecond line"


def test_style_codes_take_no_room():
    """Style codes take no room on the line."""
    s = render("**" + "bold " * 10 + "**")
    out = lines(wrap(s, 22))
    assert all(len(l) <= 22 for l in out)
    assert len(out) == 3


def test_bullets_get_a_hanging_indent():
    """Wrapped bullets get a hanging indent, and quotes repeat their bar."""
    out = lines(wrap(render("* " + TEXT), 30))
    assert out[0].startswith("• ")
    assert all(l.startswith("  ") and not l.startswith("   ") for l in out[1:])
    q = lines(wrap(render("> " + TEXT), 30))
    assert all(l.startswith("│ ") for l in q)


def test_overlong_word_is_broken_at_the_edge():
    """A word longer than the line is broken at the edge."""
    url = "https://example.com/" + "x" * 50
    out = wrap(f"see {url} ok", 30).split("\n")
    assert out[0] == "see"
    assert all(len(l) <= 30 for l in out)
    assert "".join(out[1:]).startswith(url)


@pytest.mark.parametrize("seed", range(20))
def test_streaming_matches_whole(seed):
    """Wrapping streamed pieces gives the same result as wrapping the whole text."""
    rng = random.Random(seed)
    s = render("# Title\n\n* " + TEXT + "\n\n> **" + TEXT + "**\n\n```\ncode  line\n```\n")
    w, out, i = Wrapper(25), [], 0
    while i < len(s):
        n = rng.randint(1, 7)
        out.append(w.feed(s[i:i + n]))
        i += n
    assert "".join(out) + w.finish() == wrap(s, 25)


def _apply(text: str, width: int, prefix: int = 2):
    """Run the input box's word wrap on a line of text.

    Args:
        text: The input.
        width: The window's width.
        prefix: The width of the prompt.

    Returns:
        The transformation.
    """
    doc = Document(text, len(text))
    ti = TransformationInput(None, doc, 0, lambda i: i, [("", text)], width, 10)
    return WordWrapProcessor(lambda: prefix).apply_transformation(ti)


def test_input_processor_pushes_word_to_next_row():
    """In the input box, a word that doesn't fit moves to the next row; positions map both ways."""
    cap = 20
    t = _apply("aaaa bbbb cccc doggies end", cap + 2)
    shown = "".join(f[1] for f in t.fragments)
    rows = [shown[i:i + cap] for i in range(0, len(shown), cap)]
    assert rows[0].rstrip() == "aaaa bbbb cccc"
    assert rows[1].startswith("doggies")
    d = t.source_to_display(15)            # 'd' of doggies
    assert d == cap and shown[d] == "d"
    assert t.display_to_source(d) == 15
    assert t.display_to_source(17) == 15   # inside the padding
    assert t.display_to_source(d + 3) == 18
    assert t.source_to_display(3) == 3


def test_input_processor_leaves_short_lines_alone():
    """In the input box, a line that fits is left alone."""
    t = _apply("short line", 80)
    assert t.fragments == [("", "short line")]


def test_margins_on_both_sides():
    """Margins are kept on both sides, even for broken overlong words."""
    out = lines(wrap("* " + TEXT + "\n\nword " + "x" * 50, 30, margin=3))
    text = [l for l in out if l]
    assert all(l.startswith("   ") and len(l) <= 27 for l in text)
    assert text[0].startswith("   * ")
    assert "" in out                       # blank lines stay empty
    xs = [l.strip() for l in text if set(l.strip()) == {"x"}]
    assert sum(map(len, xs)) == 50         # overlong word broken, still inside margins


def test_margin_shrinks_on_narrow_terminals():
    """The margin shrinks on narrow terminals so text still fits."""
    out = lines(wrap(TEXT, 24, margin=10))
    assert all(len(l) <= 24 for l in out)
