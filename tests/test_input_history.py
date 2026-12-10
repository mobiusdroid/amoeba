"""The Up-arrow history file: private, trimmed to the most recent entries, and gone when
input_history = false."""

from __future__ import annotations

import stat

from prompt_toolkit.history import FileHistory, InMemoryHistory

from amoeba.config import Config
from amoeba.repl import HISTORY_KEEP, input_history, trim_history


def _write(path, entries):
    h = FileHistory(str(path))
    for e in entries:
        h.store_string(e)


def _load(path) -> list[str]:
    return list(reversed(list(FileHistory(str(path)).load_history_strings())))


def test_trims_to_the_most_recent_entries(tmp_path):
    path = tmp_path / "input_history"
    entries = [f"entry {i}" if i % 3 else f"multi\nline {i}\n\n+ {i}" for i in range(50)]
    _write(path, entries)
    trim_history(path, 10)
    assert _load(path) == entries[-10:]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["input_history"]   # no temp file left


def test_a_short_history_is_not_rewritten(tmp_path):
    path = tmp_path / "input_history"
    _write(path, ["a", "b"])
    before = path.stat()
    trim_history(path, 10)
    assert path.stat().st_ino == before.st_ino and path.stat().st_mtime_ns == before.st_mtime_ns


def test_odd_content_does_not_break_trimming(tmp_path):
    path = tmp_path / "input_history"
    path.write_bytes(b"junk\n\xff\xfe\n+one\n\n# t\n+two\n+\n# t\n+three")   # no final newline
    before = _load(path)
    trim_history(path, 2)
    # prompt_toolkit drops the last character of a file without a final newline ("thre"),
    # before and after trimming alike.
    assert before == ["one", "two\n", "thre"]
    assert _load(path) == ["two\n", "thre"]


def test_enabled_history_is_private_and_trimmed(tmp_path):
    cfg = Config(data_dir=tmp_path / "data")
    (tmp_path / "data").mkdir()
    path = tmp_path / "data" / "input_history"
    _write(path, [str(i) for i in range(HISTORY_KEEP + 5)])
    path.chmod(0o644)
    h = input_history(cfg)
    assert isinstance(h, FileHistory)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert _load(path) == [str(i) for i in range(5, HISTORY_KEEP + 5)]


def test_disabled_history_deletes_the_file_and_writes_nothing(tmp_path):
    cfg = Config(data_dir=tmp_path, input_history=False)
    path = tmp_path / "input_history"
    _write(path, ["something private"])
    h = input_history(cfg)
    assert isinstance(h, InMemoryHistory) and not path.exists()
    h.append_string("typed now")
    assert not path.exists()
    assert input_history(cfg) is not None                  # fine when there is no file
