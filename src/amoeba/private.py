"""Creating files and folders that only the user can read.

Chats, memories, input history, exports and the config file (which may hold an API key)
are private: files are created 0600 and new folders 0700, whatever the umask says.
"""

from __future__ import annotations

import os
import secrets
import stat
from contextlib import contextmanager, suppress
from pathlib import Path

FILE_MODE = 0o600
DIR_MODE = 0o700


def private_dir(path: Path):
    """Create a folder (and missing parents) readable only by the user.

    An existing folder is left as it is: it may be one the user chose, like the current
    directory.

    Args:
        path: The folder to create.
    """
    path.mkdir(parents=True, exist_ok=True, mode=DIR_MODE)


def private_file(path: Path):
    """Make sure a file exists and only the user can read it (an existing one is tightened).

    Args:
        path: The file.
    """
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, FILE_MODE)
    try:
        os.fchmod(fd, FILE_MODE)
    finally:
        os.close(fd)


class UnsafeTarget(OSError):
    """An output path amoeba won't write to (a symbolic link)."""


def refuse_link(name: str | Path, dir_fd: int | None = None, shown: str | Path | None = None):
    """Raise UnsafeTarget if name is a symbolic link.

    Args:
        name: The path to check, relative to dir_fd if given.
        dir_fd: A descriptor of the folder name is in, or None for a normal path.
        shown: How to name the path in the error; name itself if None.

    Raises:
        UnsafeTarget: name is a symbolic link.
    """
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise UnsafeTarget(f"{shown or name} is a symbolic link (to "
                           f"{os.readlink(name, dir_fd=dir_fd)}); not writing through it")


def open_dir(name: str | Path, dir_fd: int | None = None, shown: str | Path | None = None) -> int:
    """Create a folder if it is missing (user-only) and open it, refusing a symbolic link.

    Files written through the returned descriptor land in this folder even if its path is
    swapped for a link afterwards.

    Args:
        name: The folder's path, relative to dir_fd if given.
        dir_fd: A descriptor of the folder containing name, or None for a normal path.
        shown: How to name the folder in errors; name itself if None.

    Returns:
        A descriptor of the folder. The caller closes it.

    Raises:
        UnsafeTarget: The folder is a symbolic link.
    """
    with suppress(FileExistsError):
        os.mkdir(name, DIR_MODE, dir_fd=dir_fd)
    refuse_link(name, dir_fd, shown)
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                   dir_fd=dir_fd)


@contextmanager
def open_private(path: str | Path, mode: str = "w", dir_fd: int | None = None):
    """open() for writing a whole file that only the user can read.

    Nothing is ever opened at the target name: the data goes into a new file created next
    to it (it can't already exist or be a link) and is then renamed over the target. A
    rename replaces whatever is at the name, a symbolic link included, instead of writing
    through it, so no file elsewhere can be changed; and an export that fails half way
    leaves the previous file as it was. A target that is a link is refused all the same,
    so it isn't silently replaced either.

    Args:
        path: The file to write; with dir_fd, a name in that folder.
        mode: The open() mode: "w" for text (UTF-8) or "wb" for bytes.
        dir_fd: A descriptor of the folder to write in, or None to use path's folder.

    Yields:
        The open file. The target is replaced only if the block finishes without an error.

    Raises:
        UnsafeTarget: The target is a symbolic link.
    """
    path = Path(path)
    own = dir_fd is None
    folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC) if own else dir_fd
    name = path.name if own else str(path)
    try:
        refuse_link(name, folder, path)
        tmp = f".{name[:60]}.{secrets.token_hex(8)}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     FILE_MODE, dir_fd=folder)
        try:
            try:
                os.fchmod(fd, FILE_MODE)    # whatever the umask says
                f = os.fdopen(fd, mode, encoding=None if "b" in mode else "utf-8")
            except BaseException:
                os.close(fd)
                raise
            with f:
                yield f
                f.flush()
                os.fsync(f.fileno())
            os.rename(tmp, name, src_dir_fd=folder, dst_dir_fd=folder)
        except BaseException:
            with suppress(OSError):
                os.unlink(tmp, dir_fd=folder)
            raise
    finally:
        if own:
            os.close(folder)


def write_private(path: str | Path, data: str | bytes, dir_fd: int | None = None):
    """Write a whole file that only the user can read, as open_private() does.

    Args:
        path: The file to write; with dir_fd, a name in that folder.
        data: The contents: text is written as UTF-8, bytes as they are.
        dir_fd: A descriptor of the folder to write in, or None to use path's folder.

    Raises:
        UnsafeTarget: The target is a symbolic link.
    """
    with open_private(path, "wb" if isinstance(data, bytes) else "w", dir_fd) as f:
        f.write(data)


def existing(paths: list[Path]) -> list[Path]:
    """Find which of the given paths already exist.

    A symbolic link is refused rather than offered for replacing.

    Args:
        paths: The paths to check.

    Returns:
        The paths that exist, in the given order.

    Raises:
        UnsafeTarget: One of the paths is a symbolic link.
    """
    for path in paths:
        refuse_link(path)
    return [path for path in paths if os.path.lexists(path)]
