"""Putting text on the clipboard, with the tools image paste also needs."""

from __future__ import annotations

import os
import shutil
import subprocess


class ClipboardError(Exception):
    """Text that can't be put on the clipboard; the message says why."""


def copy_text(text: str):
    """Put text on the clipboard via wl-copy (Wayland) or xclip (X11).

    Args:
        text: The text.

    Raises:
        ClipboardError: Neither tool is installed, or none of them worked.
    """
    commands = []
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        # Without a type, wl-copy guesses one from the text, and a reply that looks like
        # HTML would not paste as plain text.
        commands.append(["wl-copy", "--type", "text/plain"])
    if shutil.which("xclip"):
        commands.append(["xclip", "-selection", "clipboard", "-in"])
    if not commands:
        raise ClipboardError("copying needs wl-clipboard (Wayland) or xclip (X11)")
    for cmd in commands:
        try:
            # Both tools leave a process behind that serves the clipboard. With captured
            # output, run() would wait for that process. In amoeba's own session, the
            # Ctrl+C that stops a reply would end it and empty the clipboard.
            done = subprocess.run(cmd, input=text.encode("utf-8", "replace"),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0:
            return
    raise ClipboardError(f"could not copy to the clipboard ({commands[-1][0]} failed)")
