"""Creating files and folders that only the user can read.

Chats, memories, input history, exports and the config file (which may hold an API key)
are private: files are created 0600 and new folders 0700, whatever the umask says.
"""

from __future__ import annotations

import os
from pathlib import Path

FILE_MODE = 0o600
DIR_MODE = 0o700


def private_dir(path: Path):
    """Create a folder (and missing parents) readable only by the user. An existing folder
    is left as it is: it may be one the user chose, like the current directory."""
    path.mkdir(parents=True, exist_ok=True, mode=DIR_MODE)


def private_file(path: Path):
    """Make sure a file exists and only the user can read it (an existing one is tightened)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, FILE_MODE)
    try:
        os.fchmod(fd, FILE_MODE)
    finally:
        os.close(fd)


def open_private(path: Path, mode: str = "w"):
    """open() for writing, creating or truncating the file with user-only permissions."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
    try:
        os.fchmod(fd, FILE_MODE)            # an existing file keeps its mode otherwise
        return os.fdopen(fd, mode, encoding=None if "b" in mode else "utf-8")
    except BaseException:
        os.close(fd)
        raise


def write_private(path: Path, data: str | bytes):
    with open_private(path, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)
