"""amoeba: a minimal, fast terminal chat client for llama-server."""

from importlib.metadata import PackageNotFoundError, version

# Read from the installed metadata so pyproject.toml is the only place the version is set.
try:
    __version__ = version("amoeba-chat")
except PackageNotFoundError:
    # Source that was never installed (e.g. src/ on PYTHONPATH) has no metadata to read.
    __version__ = "0+unknown"
