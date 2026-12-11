"""One webui.db holds the chats and memories of every Open WebUI account. Importing must
only take one account's data: someone else's memories would go into every chat's prompt."""

from __future__ import annotations

import json
import sqlite3

import pytest

from amoeba import cli, openwebui
from amoeba.db import DB

ALICE = ("u-alice", "Alice", "alice@example.com", "alice")
BOB = ("u-bob", "Bob", "Bob@Example.com", "bob")


def _chat(cid, text):
    return json.dumps({"history": {"currentId": "m1", "messages": {
        "m1": {"id": "m1", "role": "user", "content": text}}}})


def make_db(path, users=(ALICE, BOB), chats=(), memories=(), table_chats=()):
    """chats: (id, user_id, text) with messages in the chat JSON; table_chats: the same
    with messages in chat_message (newer Open WebUI); memories: (id, user_id, content)."""
    con = sqlite3.connect(path)
    con.executescript(
        'CREATE TABLE "user" (id VARCHAR PRIMARY KEY, name, email, username, role);'
        "CREATE TABLE chat (id, user_id, title, chat, meta, created_at, updated_at,"
        " current_message_id);"
        "CREATE TABLE chat_message (id, chat_id, user_id, role, parent_id, content,"
        " created_at);"
        "CREATE TABLE memory (id, user_id, content, created_at, updated_at);")
    con.executemany('INSERT INTO "user" VALUES (?, ?, ?, ?, \'user\')', users)
    con.executemany("INSERT INTO chat VALUES (?, ?, ?, ?, '{}', 1, 1, 'm1')",
                    [(cid, uid, f"chat {cid}", _chat(cid, text)) for cid, uid, text in chats])
    for cid, uid, text in table_chats:
        con.execute("INSERT INTO chat VALUES (?, ?, ?, '{}', '{}', 1, 1, 'm1')",
                    (cid, uid, f"chat {cid}"))
        con.execute("INSERT INTO chat_message VALUES (?, ?, ?, 'user', NULL, ?, 1)",
                    (f"{cid}-m1", cid, uid, json.dumps(text)))
    con.executemany("INSERT INTO memory VALUES (?, ?, ?, 1, 1)", memories)
    con.commit()
    con.close()
    return path


SHARED = dict(chats=[("a1", "u-alice", "alice secret"), ("b1", "u-bob", "bob secret")],
              table_chats=[("a2", "u-alice", "alice table"), ("b2", "u-bob", "bob table")],
              memories=[("ma", "u-alice", "alice likes tea"), ("mb", "u-bob", "bob likes coffee")])


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Runs `amoeba import openwebui` on a webui.db found automatically (so trusted: no
    memory confirmation). Returns (run, open_db, asked)."""
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    cfg.chmod(0o600)
    webui = tmp_path / "webui"
    webui.mkdir()
    monkeypatch.setattr(openwebui, "find_data_dir", lambda: webui)
    asked = []

    def run(*flags, answers=(), **db):
        (webui / "webui.db").unlink(missing_ok=True)
        make_db(webui / "webui.db", **db)
        queue = list(answers)

        def fake_input(q):
            asked.append(q)
            if not queue:
                raise EOFError                       # no terminal / no more input
            return queue.pop(0)
        monkeypatch.setattr("builtins.input", fake_input)
        return cli.main(["--config", str(cfg), "import", "openwebui", *flags])

    def open_db():
        return DB(tmp_path / "data" / "chat.db")

    return run, open_db, asked


def contents(d):
    out = [m["content"] for m in d.memories(all_chats=True)]
    for c in d.list_chats():
        out += [m["content"] for m in d.messages(c["id"])]
    return sorted(out)


# -- a database with one owner imports as before ------------------------------------------

def test_single_owner_imports_everything_without_asking(env):
    run, open_db, asked = env
    assert run(chats=[("a1", "u-alice", "hi")], table_chats=[("a2", "u-alice", "there")],
               memories=[("ma", "u-alice", "likes tea")]) == 0
    assert asked == []
    assert contents(open_db()) == ["hi", "likes tea", "there"]


def test_users_without_data_do_not_count(env):
    run, open_db, asked = env
    run(users=[ALICE, BOB, ("u-carol", "Carol", "c@x", "carol")],
        chats=[("a1", "u-alice", "hi")])
    assert asked == [] and contents(open_db()) == ["hi"]


def test_database_without_user_columns_imports_everything(tmp_path):
    p = tmp_path / "webui.db"
    con = sqlite3.connect(p)
    con.executescript("CREATE TABLE chat (id, title, chat, updated_at);"
                      "CREATE TABLE memory (id, content, created_at);"
                      "INSERT INTO memory VALUES ('m', 'x', 1);")
    con.commit()
    con.close()
    assert openwebui.data_owners(p) == []
    assert len(openwebui.load_memories_from_db(p, "anyone")) == 1


# -- several owners: ask, or --user --------------------------------------------------------

def test_several_owners_are_listed_and_the_chosen_one_imported(env, capsys):
    run, open_db, asked = env
    assert run(answers=["2"], **SHARED) == 0
    out = capsys.readouterr().out
    assert "holds data for 2 users" in out
    assert "Alice <alice@example.com> (@alice)" in out and "2 chat(s), 1 memory" in out
    assert len(asked) == 1
    listed = [line for line in out.splitlines() if line.startswith("  1.")][0]
    want = "bob" if "Alice" in listed else "alice"
    assert contents(open_db()) == sorted([f"{want} secret", f"{want} table",
                                          f"{want} likes " + ("coffee" if want == "bob" else "tea")])


@pytest.mark.parametrize("answers", [[], [""], ["0"], ["3"], ["alice"], ["1-2"], ["-1"]])
def test_no_valid_choice_imports_nothing(env, capsys, answers):
    run, open_db, _ = env
    assert run(answers=answers, **SHARED) == 1
    assert "nothing imported" in capsys.readouterr().out
    assert contents(open_db()) == []


@pytest.mark.parametrize("wanted", ["alice@example.com", "ALICE@example.COM", "alice",
                                    " Alice ", "u-alice"])
def test_user_option_picks_without_asking(env, wanted):
    run, open_db, asked = env
    assert run("--user", wanted, **SHARED) == 0
    assert asked == []
    assert contents(open_db()) == ["alice likes tea", "alice secret", "alice table"]


def test_user_option_matches_email_in_any_case(env):
    run, open_db, _ = env
    assert run("--user", "bob@example.com", **SHARED) == 0
    assert contents(open_db()) == ["bob likes coffee", "bob secret", "bob table"]


@pytest.mark.parametrize("wanted", ["carol", "Alice Smith", "u-ALICE", ""])
def test_unknown_user_option_imports_nothing(env, capsys, wanted):
    run, open_db, asked = env
    assert run("--user", wanted, **SHARED) == 1
    err = capsys.readouterr().err
    assert "no user" in err and "alice@example.com" in err
    assert asked == [] and contents(open_db()) == []


def test_user_option_on_a_single_owner_database_must_match(env):
    run, open_db, _ = env
    assert run("--user", "bob", chats=[("a1", "u-alice", "hi")]) == 1
    assert contents(open_db()) == []
    assert run("--user", "alice", chats=[("a1", "u-alice", "hi")]) == 0
    assert contents(open_db()) == ["hi"]


def test_ambiguous_user_option_asks_for_the_id(env, capsys):
    run, open_db, _ = env
    twins = [("u1", "A", "same@x", "a1"), ("u2", "B", "same@x", "b1")]
    assert run("--user", "same@x", users=twins,
               memories=[("m1", "u1", "one"), ("m2", "u2", "two")]) == 1
    assert "several users match" in capsys.readouterr().err
    assert run("--user", "u2", users=twins,
               memories=[("m1", "u1", "one"), ("m2", "u2", "two")]) == 0
    assert contents(open_db()) == ["two"]


def test_list_and_select_only_show_the_chosen_users_chats(env, capsys):
    run, _, _ = env
    assert run("--list", "--user", "alice", **SHARED) == 0
    out = capsys.readouterr().out
    assert "chat a1" in out and "chat a2" in out and "chat b" not in out


def test_memories_only_are_filtered_too(env):
    run, open_db, _ = env
    assert run("--no-chats", "--user", "bob", **SHARED) == 0
    assert contents(open_db()) == ["bob likes coffee"]


def test_chats_only_are_filtered_too(env):
    run, open_db, _ = env
    assert run("--no-memories", "--user", "bob", **SHARED) == 0
    assert contents(open_db()) == ["bob secret", "bob table"]


def test_export_file_chats_are_kept_but_database_memories_filtered(env, tmp_path):
    run, open_db, _ = env
    f = tmp_path / "export.json"
    f.write_text(json.dumps([{"id": "f1", "title": "file", "chat": json.loads(_chat("f1", "from file"))}]))
    assert run(str(f), "--user", "alice", answers=["y"], **SHARED) == 0  # memories: confirm
    assert contents(open_db()) == ["alice likes tea", "from file"]


def test_export_file_without_memories_does_not_ask(env, tmp_path):
    run, open_db, asked = env
    f = tmp_path / "export.json"
    f.write_text(json.dumps([{"id": "f1", "title": "file", "chat": json.loads(_chat("f1", "x"))}]))
    assert run(str(f), "--no-memories", **SHARED) == 0
    assert asked == [] and contents(open_db()) == ["x"]


def test_named_database_asks_whose_data_then_confirms_memories(env, tmp_path):
    run, open_db, asked = env
    other = make_db(tmp_path / "other.db", **SHARED)
    assert run("--db", str(other), answers=["1", "y"], **SHARED) == 0
    assert len(asked) == 2 and "Import these memories" in asked[1]
    assert len(contents(open_db())) == 3


# -- the database is untrusted: odd owners and names ---------------------------------------

def test_odd_user_ids_are_kept_apart_and_selectable(tmp_path):
    p = make_db(tmp_path / "webui.db",
                memories=[("m1", None, "nobody's"), ("m2", 7, "number"), ("m3", b"\xff", "blob"),
                          ("m4", "u-alice", "alice")])
    owners = openwebui.data_owners(p)
    assert len(owners) == 4
    for o in owners:
        rows = openwebui.load_memories_from_db(p, o["id"])
        assert len(rows) == 1
    labels = {openwebui.owner_label(o) for o in owners}
    assert "(no user)" in labels and "(unknown user 7)" in labels


def test_hostile_names_are_shown_safely(env, capsys):
    run, _, _ = env
    users = [("u1", "Eve\x1b[2J", "e@x‮", "eve"), BOB]
    run(users=users, memories=[("m1", "u1", "a"), ("m2", "u-bob", "b")])
    out = capsys.readouterr().out
    assert "\x1b" not in out and "Eve" in out


def test_user_table_without_expected_columns(tmp_path):
    p = tmp_path / "webui.db"
    con = sqlite3.connect(p)
    con.executescript('CREATE TABLE "user" (id); INSERT INTO "user" VALUES (\'u1\');'
                      "CREATE TABLE memory (id, user_id, content, created_at);"
                      "INSERT INTO memory VALUES ('m', 'u1', 'x', 1);"
                      "INSERT INTO memory VALUES ('n', 'u2', 'y', 1);")
    con.commit()
    con.close()
    owners = openwebui.data_owners(p)
    assert sorted(openwebui.owner_label(o) for o in owners) == ["(unknown user 'u1')",
                                                               "(unknown user 'u2')"]
    assert openwebui.owner_matches(owners[0], owners[0]["id"])


def test_loaders_with_all_are_unchanged(tmp_path):
    p = make_db(tmp_path / "webui.db", **SHARED)
    assert len(openwebui.load_chats_from_db(p)) == 4
    assert len(openwebui.load_memories_from_db(p)) == 2
    assert [c["id"] for c in openwebui.load_chats_from_db(p, "u-bob")] == ["b1", "b2"]
