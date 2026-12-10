"""Text from import files and from the model is parsed in linear time: crafted input
must not stall an import or a background compaction."""

from __future__ import annotations

import time

import pytest

from amoeba import compaction, openwebui


def quick(f, text, limit=1.0):
    """f(text) must finish well within `limit` seconds. (The regexes these replace took
    several seconds on these inputs, and hours on inputs ten times larger.)"""
    start = time.monotonic()
    result = f(text)
    assert time.monotonic() - start < limit
    return result


# -- removing Open WebUI's <details> blocks from imported messages ------------------
@pytest.mark.parametrize("text, expected", [
    ('<details type="reasoning" done="true">\nthinking\n</details>\n\nAnswer', "Answer"),
    ('A<details type="tool_calls">x</details>B', "AB"),
    ('<details type="code_interpreter" a="1">x</details>  \n tail', "tail"),
    ('<details\n type="reasoning">x</details>after', "after"),
    ('<details type="other">kept</details>', '<details type="other">kept</details>'),
    ("<details>kept</details>", "<details>kept</details>"),
    ('<details type="reasoning">no end', '<details type="reasoning">no end'),
    ('<details type="reasoning" no closing bracket', '<details type="reasoning" no closing bracket'),
    ('one<details type="reasoning">a</details>two<details type="reasoning">b</details>three',
     "onetwothree"),
    ('<details type="reasoning">a</details><details type="reasoning">open', '<details type="reasoning">open'),
    ("plain text", "plain text"),
])
def test_details_blocks_are_removed(text, expected):
    assert openwebui.clean_content(text) == expected


@pytest.mark.parametrize("text", [
    '<details type="reasoning">x' * 12000,                # opening tags never closed
    '<details type="reasoning"' * 12000,                  # no ">" at all
    '<details type="other">x</details>' * 12000,          # blocks that aren't removed
    '<details type="reasoning">a</details>\n' * 12000,    # many real blocks
])
def test_cleaning_imported_text_is_fast(text):
    quick(openwebui.clean_content, text)


# -- reading the compaction reply ------------------------------------------------------
@pytest.mark.parametrize("text", [
    "\n" * 40000,                                         # thousands of blank lines
    "*\n" * 20000,
    "NEW MEMORIES" + " " * 40000 + "x",                   # heading followed by many spaces
    "SUMMARY" + " " * 40000,
    "SUMMARY:\n" + "_\n" * 20000 + "text",
])
def test_reading_the_compaction_reply_is_fast(text):
    quick(compaction.parse, text)


@pytest.mark.parametrize("text, expected", [
    # decoration lines next to a heading belong to it, as before
    ("SUMMARY:\n\n_\n\n- a fact\n**\nNEW MEMORIES:\n- likes tea", ("- a fact", ["likes tea"])),
    ("## Summary\n- x\n\n---\n\n**New memories:**\nNONE", ("- x\n\n---", [])),
    ("SUMMARY", ("SUMMARY", [])),                         # a heading needs a line after it
    ("SUMMARY: the trip\n- y", ("SUMMARY: the trip\n- y", [])),
])
def test_heading_edge_cases(text, expected):
    assert compaction.parse(text) == expected
