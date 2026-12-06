"""Import every module, so syntax errors in untested modules (repl, cli) still fail the suite."""

import importlib
import pkgutil

import pytest

import amoeba

# __main__ runs the app on import, so it is skipped.
MODULES = sorted(m.name for m in pkgutil.walk_packages(amoeba.__path__, "amoeba.")
                 if m.name != "amoeba.__main__")


def test_modules_found():
    assert "amoeba.repl" in MODULES and "amoeba.cli" in MODULES


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)
