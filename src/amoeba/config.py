"""Configuration: ~/.config/amoeba/config.toml plus environment overrides."""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from amoeba.private import private_dir, write_private


def _xdg(var: str, default: str) -> Path:
    """Find a base folder from an XDG environment variable.

    Args:
        var: The variable's name, e.g. XDG_CONFIG_HOME.
        default: The folder to use under the home folder if the variable is unset or empty.

    Returns:
        The folder.
    """
    value = os.environ.get(var)
    return Path(value) if value else Path.home() / default


CONFIG_PATH = _xdg("XDG_CONFIG_HOME", ".config") / "amoeba" / "config.toml"
DEFAULT_DATA_DIR = _xdg("XDG_DATA_HOME", ".local/share") / "amoeba"

DEFAULT_CONFIG_TEXT = """\
# amoeba configuration

# Base URL of llama-server (no trailing /v1).
server_url = "http://127.0.0.1:9931"

# API key, if llama-server was started with --api-key / LLAMA_ARG_API_KEY.
# Can also be provided with the AMOEBA_API_KEY environment variable.
api_key = ""

# Model name sent with each request. llama-server ignores this; leave empty.
model = ""

# Default system prompt for new chats ("" = none). Per-chat override: /system
system_prompt = ""

# Max tokens of context to send. 0 = use the server's context size.
# A lower value makes the first turn of a long chat faster to process.
context_limit = 0

# Tokens kept free for the model's reply when fitting history into context.
reply_reserve = 4096

# Compaction: when a chat nears the context limit, the model writes a summary of the
# conversation so far and older messages are then sent only as that summary.
auto_compact = true
compact_at = 0.85       # compact after a reply once the context is this full (0-1)
compact_keep = 0.35     # share of the context kept as verbatim recent messages afterwards
summary_words = 700     # target length of the summary

# Only the most recent message(s) with images send them to the model; older images are
# replaced by a short note. Each image sent costs ~a minute whenever the server's cache is
# lost if the vision encoder runs on the CPU (--no-mmproj-offload). 0 = never resend images.
images_kept = 1

# Print the model's reasoning/thinking text (dimmed) if it produces any.
show_reasoning = false

# Format the model's markdown (bold, headings, bullets, code) instead of showing the raw
# **markers**. Only in a terminal; piped output stays plain.
render_markdown = true

# Colour theme for code blocks: any Pygments style, e.g. monokai, dracula, one-dark,
# github-dark, or for light terminals: default, friendly, solarized-light.
code_theme = "monokai"

# Blank columns kept on the left and right of replies and of messages shown from
# history (0 = full width).
reply_margin = 3

# Print a timing line (prompt/generation speed) after every reply.
show_stats = true

# Editor for /edit and /memories edit ("" = $VISUAL, $EDITOR, then nano/vi).
editor = ""

# Keep what you type in each chat (the last 1000 entries per chat) for Up-arrow recall in
# later sessions, in the database; deleting a chat deletes them. false: keep it for this
# session only, and delete what earlier sessions stored.
input_history = true

# Where the database lives ("" = ~/.local/share/amoeba).
data_dir = ""

# Extra sampling parameters passed straight to llama-server, e.g.:
[sampling]
# temperature = 0.7
# top_p = 0.95
# top_k = 40
# min_p = 0.05
# max_tokens = 2048
"""


@dataclass
class Config:
    """amoeba's settings, from the config file and the environment.

    The settings are explained in DEFAULT_CONFIG_TEXT, which becomes the config file.

    Attributes:
        server_url: llama-server's base URL, without /v1.
        api_key: The API key sent to llama-server; "" for none.
        model: The model name sent with each request.
        system_prompt: The default system prompt for new chats.
        context_limit: The most tokens of context to send; 0 for the server's context size.
        reply_reserve: Tokens kept free for the reply.
        show_reasoning: Whether the model's reasoning text is printed.
        auto_compact: Whether long chats are compacted automatically.
        compact_at: How full the context may get (0-1) before a reply triggers compaction.
        compact_keep: The share of the context kept as word-for-word recent messages.
        summary_words: The target length of a summary.
        images_kept: How many recent messages with images send them to the model.
        show_stats: Whether a timing line is printed after each reply.
        render_markdown: Whether replies are formatted instead of shown as raw Markdown.
        code_theme: The Pygments style for code blocks.
        reply_margin: Blank columns left and right of replies and history.
        editor: The editor for /edit and /memories edit; "" to use $VISUAL or $EDITOR.
        input_history: Whether typed input is kept in the database for later sessions.
        data_dir: The folder holding the database.
        sampling: Extra sampling parameters passed to llama-server as they are.
        path: The config file these settings came from.
    """

    server_url: str = "http://127.0.0.1:9931"
    api_key: str = ""
    model: str = ""
    system_prompt: str = ""
    context_limit: int = 0
    reply_reserve: int = 4096
    show_reasoning: bool = False
    auto_compact: bool = True
    compact_at: float = 0.85
    compact_keep: float = 0.35
    summary_words: int = 700
    images_kept: int = 1
    show_stats: bool = True
    render_markdown: bool = True
    code_theme: str = "monokai"
    reply_margin: int = 3
    editor: str = ""
    input_history: bool = True
    data_dir: Path = DEFAULT_DATA_DIR
    sampling: dict = field(default_factory=dict)
    path: Path = CONFIG_PATH

    @property
    def db_path(self) -> Path:
        """The path of the chat database, in data_dir."""
        return self.data_dir / "chat.db"


def _own_group(gid: int) -> bool:
    """Check whether gid is the user's private group.

    That is a group as on Debian/Ubuntu: named after the user, with nobody else in it, so
    group write access gives no one else access.

    Args:
        gid: The group id.

    Returns:
        True if it is the user's private group.
    """
    import grp
    import pwd
    try:
        me = pwd.getpwuid(os.getuid())
        group = grp.getgrgid(gid)
    except KeyError:
        return False
    return (group.gr_name == me.pw_name and set(group.gr_mem) <= {me.pw_name}
            and all(u.pw_gid != gid or u.pw_uid == me.pw_uid for u in pwd.getpwall()))


def _others_can_write(st: os.stat_result) -> bool:
    """Check whether anyone other than the user can write to a file or folder.

    Args:
        st: The file's or folder's stat result.

    Returns:
        True if it is writable by others, or by a group that isn't the user's private group.
    """
    return bool(st.st_mode & 0o002 or (st.st_mode & 0o020 and not _own_group(st.st_gid)))


def _folders(path: Path) -> list[Path]:
    """List every folder whose entries decide which file opening `path` reads.

    These are the folders on the way to it, both as written and after symlinks are followed
    (whoever can write to a folder can swap a symlink or subfolder in it). Like ssh, the
    walk up stops at the home folder for files inside it, and goes on to / otherwise.

    Args:
        path: The file.

    Returns:
        The folders, without duplicates.
    """
    try:
        home = Path.home().resolve()
    except (RuntimeError, KeyError):
        home = None

    def up(folder: Path):
        """Walk up from a folder to the home folder or /.

        Args:
            folder: Where to start.

        Yields:
            folder, then each parent, ending at the home folder or /.
        """
        while True:
            yield folder
            if folder == home or folder.parent == folder:
                return
            folder = folder.parent

    starts = [path.resolve().parent]
    for written in up(Path(os.path.abspath(path)).parent):   # as written, not resolved
        resolved = written.resolve()
        starts.append(resolved)
        if resolved == home:
            break
    return list(dict.fromkeys(f for start in starts for f in up(start)))


def _untrusted(path: Path) -> str | None:
    """Explain why the config file can't be trusted, if it can't.

    Like ssh with its own config: the file can run a command (`editor`) and choose where
    chats and the key are sent, so anyone who can change it, or replace it or a folder above
    it, could act as you.

    Args:
        path: The config file.

    Returns:
        The reason, with the chmod that fixes it where there is one; None if it is safe.
    """
    if not hasattr(os, "getuid"):
        return None
    me = os.getuid()
    real = path.resolve()
    st = real.stat()
    if st.st_uid not in (me, 0):
        return f"{real} belongs to another user"
    if _others_can_write(st):
        return f"other users can change {real}; fix with: chmod go-w {real}"
    for folder in _folders(path):
        st = folder.stat()
        if st.st_uid not in (me, 0):
            return f"the folder {folder} belongs to another user"
        # A sticky folder (like /tmp) lets others add files but not replace this one.
        if _others_can_write(st) and not st.st_mode & 0o1000:
            return f"other users can replace files in {folder}; fix with: chmod go-w {folder}"
    return None


def load(path: str | os.PathLike | None = None) -> Config:
    """Load the config file and apply environment overrides.

    A missing file gives the defaults. AMOEBA_URL overrides server_url; AMOEBA_API_KEY, then
    the file, then LLAMA_ARG_API_KEY give the API key.

    Args:
        path: The config file; $AMOEBA_CONFIG or CONFIG_PATH if None.

    Returns:
        The settings.

    Raises:
        SystemExit: The file can't be trusted or isn't valid TOML.
    """
    path = Path(path or os.environ.get("AMOEBA_CONFIG") or CONFIG_PATH).expanduser()
    cfg = Config(path=path)
    raw: dict = {}
    if path.exists():
        problem = _untrusted(path)
        if problem:
            sys.exit(f"amoeba: not using the config file: {problem}")
        try:
            raw = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError as e:
            sys.exit(f"amoeba: error in {path}: {e}")
    if raw.get("api_key") and path.stat().st_mode & 0o077:
        print(f"amoeba: {path} holds an API key and other users can read it;"
              f" fix with: chmod 600 {path}", file=sys.stderr)
    for key, value in raw.items():
        if key == "data_dir":
            if value:
                cfg.data_dir = Path(value).expanduser()
        elif key in ("path",) or not hasattr(cfg, key):
            print(f"amoeba: ignoring unknown config key {key!r}", file=sys.stderr)
        else:
            setattr(cfg, key, value)

    cfg.server_url = os.environ.get("AMOEBA_URL", cfg.server_url).rstrip("/")
    if cfg.server_url.endswith("/v1"):
        cfg.server_url = cfg.server_url[:-3]
    cfg.api_key = (
        os.environ.get("AMOEBA_API_KEY")
        or cfg.api_key
        or os.environ.get("LLAMA_ARG_API_KEY", "")
    )
    return cfg


def write_default(path: Path) -> bool:
    """Create a commented default config file that only the user can read.

    Args:
        path: Where to create it.

    Returns:
        True if it was created, False if it already exists.
    """
    if path.exists():
        return False
    private_dir(path.parent)
    write_private(path, DEFAULT_CONFIG_TEXT)    # it may get an API key
    return True
