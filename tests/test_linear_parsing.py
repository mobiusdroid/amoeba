"""Text from the model is parsed in linear time: crafted input must not stall a
background compaction."""

from __future__ import annotations

import time

import pytest

from amoeba import compaction


def quick(f, text, limit=1.0):
    """f(text) must finish well within `limit` seconds. (The regexes these replace took
    several seconds on these inputs, and hours on inputs ten times larger.)

    Args:
        f: The function to time.
        text: Its input.
        limit: The most seconds it may take.

    Returns:
        What f returned.
    """
    start = time.monotonic()
    result = f(text)
    assert time.monotonic() - start < limit
    return result


@pytest.mark.parametrize("text", [
    "\n" * 40000,                                         # thousands of blank lines
    "*\n" * 20000,
    "NEW MEMORIES" + " " * 40000 + "x",                   # heading followed by many spaces
    "SUMMARY" + " " * 40000,
    "SUMMARY:\n" + "_\n" * 20000 + "text",
])
def test_reading_the_compaction_reply_is_fast(text):
    """Hostile compaction replies are parsed quickly."""
    quick(compaction.parse, text)


@pytest.mark.parametrize("text, expected", [
    # decoration lines next to a heading belong to it, as before
    ("SUMMARY:\n\n_\n\n- a fact\n**\nNEW MEMORIES:\n- likes tea", ("- a fact", ["likes tea"])),
    ("## Summary\n- x\n\n---\n\n**New memories:**\nNONE", ("- x\n\n---", [])),
    ("SUMMARY", ("SUMMARY", [])),                         # a heading needs a line after it
    ("SUMMARY: the trip\n- y", ("SUMMARY: the trip\n- y", [])),
])
def test_heading_edge_cases(text, expected):
    """Decoration lines belong to headings, and a heading needs a line after it."""
    assert compaction.parse(text) == expected
