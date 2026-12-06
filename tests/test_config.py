"""Configuration loading."""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path

import pytest

from amoeba import config
from amoeba.config import Config


def write(tmp_path, text: str) -> Path:
    p = tmp_path / "config.toml"
    p.write_text(text)
    return p


def test_missing_file_gives_defaults(tmp_path):
    cfg = config.load(tmp_path / "nope.toml")
    assert cfg.server_url == "http://127.0.0.1:9931"
    assert cfg.images_kept == 1 and cfg.render_markdown is True and cfg.auto_compact is True


def test_values_from_file(tmp_path):
    cfg = config.load(write(tmp_path, 'context_limit = 32768\nimages_kept = 3\n'
                                      'data_dir = "~/somewhere"\n[sampling]\ntemperature = 0.5\n'))
    assert cfg.context_limit == 32768 and cfg.images_kept == 3
    assert cfg.data_dir == Path.home() / "somewhere"
    assert cfg.db_path == Path.home() / "somewhere" / "chat.db"
    assert cfg.sampling == {"temperature": 0.5}


def test_unknown_keys_are_reported(tmp_path, capsys):
    config.load(write(tmp_path, 'bogus = 1\npath = "x"\n'))
    err = capsys.readouterr().err
    assert "'bogus'" in err and "'path'" in err


def test_invalid_toml_exits(tmp_path):
    with pytest.raises(SystemExit):
        config.load(write(tmp_path, "this is = = not toml"))


@pytest.mark.parametrize("url", ["http://h:1/v1", "http://h:1/", "http://h:1/v1/", "http://h:1"])
def test_server_url_is_normalized(tmp_path, url):
    assert config.load(write(tmp_path, f'server_url = "{url}"')).server_url == "http://h:1"


def test_env_overrides(tmp_path, monkeypatch):
    path = write(tmp_path, 'server_url = "http://file"\napi_key = "from-file"')
    monkeypatch.setenv("LLAMA_ARG_API_KEY", "from-llama-env")
    assert config.load(path).api_key == "from-file"
    monkeypatch.setenv("AMOEBA_API_KEY", "from-env")
    monkeypatch.setenv("AMOEBA_URL", "http://env/v1")
    cfg = config.load(path)
    assert cfg.api_key == "from-env" and cfg.server_url == "http://env"


def test_llama_key_used_as_last_resort(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_API_KEY", "k")
    assert config.load(tmp_path / "none.toml").api_key == "k"


def test_config_path_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("AMOEBA_CONFIG", str(write(tmp_path, "context_limit = 5")))
    assert config.load().context_limit == 5


def test_default_config_text_matches_dataclass(tmp_path):
    """Every key in the commented default config must be a real setting with the same default."""
    assert config.write_default(tmp_path / "c" / "config.toml") is True
    assert config.write_default(tmp_path / "c" / "config.toml") is False
    raw = tomllib.loads((tmp_path / "c" / "config.toml").read_text())
    defaults = Config()
    fields = {f.name for f in dataclasses.fields(Config)}
    for key, value in raw.items():
        assert key in fields, key
        if key == "data_dir":
            continue
        assert getattr(defaults, key) == value, key
