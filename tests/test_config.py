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


# -- a config others can change is refused -------------------------------------------
def _cfg_in(folder, mode=0o600, folder_mode=0o700):
    folder.mkdir(exist_ok=True)
    p = folder / "config.toml"
    p.write_text('editor = "nano"\n')
    p.chmod(mode)
    folder.chmod(folder_mode)
    return p


def _refused(path) -> str:
    with pytest.raises(SystemExit) as e:
        config.load(path)
    return str(e.value)


def test_private_config_is_used(tmp_path):
    assert config.load(_cfg_in(tmp_path / "c")).editor == "nano"


def test_world_writable_config_is_refused(tmp_path):
    p = _cfg_in(tmp_path / "c", mode=0o666)
    assert f"other users can change {p}; fix with: chmod go-w {p}" in _refused(p)


def test_group_writable_config(tmp_path, monkeypatch):
    p = _cfg_in(tmp_path / "c", mode=0o660)
    monkeypatch.setattr(config, "_own_group", lambda gid: True)    # Ubuntu's private group
    assert config.load(p).editor == "nano"
    monkeypatch.setattr(config, "_own_group", lambda gid: False)   # a shared group
    assert "other users can change" in _refused(p)


def test_config_in_a_folder_others_can_write_is_refused(tmp_path):
    p = _cfg_in(tmp_path / "c", folder_mode=0o777)
    assert f"other users can replace files in {p.parent}" in _refused(p)


def test_config_in_a_sticky_shared_folder_is_used(tmp_path):
    assert config.load(_cfg_in(tmp_path / "c", folder_mode=0o1777)).editor == "nano"


def test_symlink_to_a_config_in_an_open_folder_is_refused(tmp_path):
    real = _cfg_in(tmp_path / "open", folder_mode=0o777)
    (tmp_path / "home").mkdir(mode=0o700)
    link = tmp_path / "home" / "config.toml"
    link.symlink_to(real)
    assert "other users can replace files in" in _refused(link)



def test_config_below_a_folder_others_can_write_is_refused(tmp_path):
    # Whoever can write to `shared` can rename `mine` away and put their own in its place.
    shared = tmp_path / "shared"
    shared.mkdir()
    p = _cfg_in(shared / "mine")
    shared.chmod(0o777)
    try:
        assert f"other users can replace files in {shared}" in _refused(p)
    finally:
        shared.chmod(0o700)


def test_config_reached_through_a_symlink_in_an_open_folder_is_refused(tmp_path):
    real = _cfg_in(tmp_path / "private")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "link").symlink_to(tmp_path / "private")      # others could swap this link
    shared.chmod(0o777)
    try:
        assert f"other users can replace files in {shared}" in _refused(shared / "link" / real.name)
    finally:
        shared.chmod(0o700)


def test_folders_above_home_are_not_checked(tmp_path, monkeypatch):
    # Like ssh: the walk up stops at the home folder.
    above = tmp_path / "above"
    home = above / "home"
    home.mkdir(parents=True, mode=0o700)
    p = _cfg_in(home / ".config")
    above.chmod(0o777)
    monkeypatch.setattr(config.Path, "home", classmethod(lambda cls: home))
    try:
        assert config.load(p).editor == "nano"
        assert home in config._folders(p) and above not in config._folders(p)
        home.chmod(0o777)
        assert f"other users can replace files in {home}" in _refused(p)
    finally:
        home.chmod(0o700)
        above.chmod(0o700)


def test_folders_outside_home_are_checked_up_to_the_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    folders = config._folders(_cfg_in(tmp_path / "c"))
    assert folders[0] == (tmp_path / "c").resolve() and folders[-1] == config.Path("/")
    assert tmp_path.resolve() in folders

def test_config_owned_by_someone_else_is_refused(tmp_path, monkeypatch):
    p = _cfg_in(tmp_path / "c")
    monkeypatch.setattr(config.os, "getuid", lambda: 12345)
    assert "belongs to another user" in _refused(p)


def test_own_group_check_matches_this_machine():
    import grp
    import os
    import pwd
    me = pwd.getpwuid(os.getuid())
    group = grp.getgrgid(me.pw_gid)
    expected = group.gr_name == me.pw_name and set(group.gr_mem) <= {me.pw_name}
    if not expected:
        assert not config._own_group(me.pw_gid)
    assert not config._own_group(0)                      # root's group is never ours


def test_cli_refuses_an_unsafe_config(tmp_path):
    from amoeba import cli
    p = _cfg_in(tmp_path / "c", mode=0o666)
    with pytest.raises(SystemExit) as e:
        cli.main(["--config", str(p), "list"])
    assert "not using the config file" in str(e.value)
