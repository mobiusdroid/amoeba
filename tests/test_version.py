import tomllib
from pathlib import Path

import amoeba

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_version_matches_pyproject():
    """__version__ is the version pyproject.toml sets."""
    with PYPROJECT.open("rb") as f:
        expected = tomllib.load(f)["project"]["version"]
    assert amoeba.__version__ == expected
