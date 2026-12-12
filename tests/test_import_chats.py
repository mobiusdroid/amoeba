"""`amoeba import chats FILE`: amoeba's own JSONL comes back exactly as it was exported, and
plain OpenAI-format chats from other tools import too. The file is untrusted."""

from __future__ import annotations

import base64
import json
import random
from datetime import datetime

import pytest

from conftest import PNG

from amoeba import cli, exporters, importers
from amoeba.attachments import render_text
from amoeba.db import DB

ESC = "\x1b"


def png_url(data=PNG):
    """Encode image bytes as a PNG data: URL.

    Args:
        data: The bytes.

    Returns:
        The data: URL.
    """
    return "data:image/png;base64," + base64.b64encode(data).decode()


def full_chat(db):
    """Create a chat using everything the format carries: system prompt, summary, reasoning,
    metadata, text files, a missing image and an image.

    Args:
        db: The database.

    Returns:
        The chat's id.
    """
    chat = db.create_chat("A chat", system_prompt="Be brief.", created_at=1_700_000_000,
                          updated_at=1_700_000_500)
    db.add_message(chat, "user", "hello", created_at=1_700_000_001, touch=False)
    db.add_message(chat, "assistant", "hi", model="gemma-3", reasoning="greet back",
                   created_at=1_700_000_002, touch=False,
                   meta={"finish_reason": "stop", "usage": {"completion_tokens": 1},
                         "interrupted": True, "timings": {"predicted_n": 1}})
    mid = db.add_message(chat, "user", "see attached", created_at=1_700_000_003, touch=False)
    db.add_attachment(mid, "text", "notes.txt", "text/plain", text="file text\n```\ncode\n```")
    db.add_attachment(mid, "text", "empty.txt", "text/plain", text="")
    db.add_attachment(mid, "image", "gone.png", "image/png")
    db.add_attachment(mid, "image", "photo.png", "image/png", data=PNG)
    db.add_message(chat, "assistant", "", reasoning="only thinking", created_at=1_700_000_004,
                   touch=False)
    db.add_message(chat, "assistant", "ok", created_at=1_700_000_005, touch=False)
    db.set_summary(chat, "they said hello", db.messages(chat)[1]["id"])
    return chat


def export(db, path, ids=None):
    """Export chats to JSONL and read the records back.

    Args:
        db: The database.
        path: The file to write.
        ids: The chats to export; all if None.

    Returns:
        The parsed records, one per chat.
    """
    exporters.export_jsonl(db, ids or exporters.chat_ids_or_all(db, None), path)
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_lines(path, *records):
    """Write a JSONL file.

    Args:
        path: The file.
        *records: Each line: a dict is written as JSON, a string as it is.

    Returns:
        The file's path.
    """
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in records))
    return path


def read(path):
    """Read the chats in a JSONL file.

    Args:
        path: The file.

    Returns:
        The chats and the problems found.
    """
    chats, problems = importers.read_chats(path)
    return chats, problems


def test_export_import_export_is_identical(tmp_path):
    """Exporting, importing and exporting again gives an identical file."""
    a = DB(tmp_path / "a.db")
    full_chat(a)
    a.create_chat("second", created_at=1_700_001_000)
    a.add_message(a.list_chats()[0]["id"], "user", "x")
    first = export(a, tmp_path / "one.jsonl")

    b = DB(tmp_path / "b.db")
    chats, problems = read(tmp_path / "one.jsonl")
    assert problems == []
    stats = importers.import_chats(b, chats)
    assert stats["imported"] == 2 and not stats["notes"]
    second = export(b, tmp_path / "two.jsonl")
    assert second == first


def test_round_trip_keeps_what_amoeba_uses(tmp_path):
    """A round trip keeps messages, attachments, ids, the summary and its coverage."""
    a = DB(tmp_path / "a.db")
    full_chat(a)
    export(a, tmp_path / "x.jsonl")
    b = DB(tmp_path / "b.db")
    importers.import_chats(b, read(tmp_path / "x.jsonl")[0])
    [chat] = b.list_chats()
    row = b.get_chat(chat["id"])
    assert row["system_prompt"] == "Be brief." and row["summary"] == "they said hello"
    msgs = b.messages(chat["id"])
    assert row["summary_upto_id"] == msgs[1]["id"]
    assert [m["content"] for m in msgs] == ["hello", "hi", "see attached", "", "ok"]
    assert msgs[1]["model"] == "gemma-3" and msgs[3]["reasoning"] == "only thinking"
    atts = b.attachments_for_chat(chat["id"])[msgs[2]["id"]]
    assert [(x["kind"], x["name"]) for x in atts] == [
        ("text", "notes.txt"), ("text", "empty.txt"), ("image", "gone.png"), ("image", "photo.png")]
    assert atts[0]["text"] == "file text\n```\ncode\n```" and atts[1]["text"] == ""
    assert atts[2]["data"] is None and atts[3]["data"] == PNG
    assert [m["uuid"] for m in msgs] == [m["uuid"] for m in a.messages(a.list_chats()[0]["id"])]


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Provide a way to run `amoeba import chats` with a private test config and scripted answers.

    Returns:
        A function running the command (with answers= for the questions), a function opening
        the test database, and the list the questions asked are recorded in.
    """
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    cfg.chmod(0o600)
    asked = []

    def run(*args, answers=()):
        """Run `amoeba import chats` with these arguments.

        Args:
            *args: The arguments after "import chats".
            answers: The answers to give, in order; none left means no terminal.

        Returns:
            The exit status.
        """
        queue = list(answers)

        def fake_input(q):
            """Record the question and give the next answer.

            Args:
                q: The question.

            Returns:
                The next answer.

            Raises:
                EOFError: No answers are left.
            """
            asked.append(q)
            if not queue:
                raise EOFError
            return queue.pop(0)
        monkeypatch.setattr("builtins.input", fake_input)
        return cli.main(["--config", str(cfg), "import", "chats", *map(str, args)])

    return run, lambda: DB(tmp_path / "data" / "chat.db"), asked


def test_importing_twice_skips_and_never_adds_a_summary(env, tmp_path, capsys):
    """Importing a chat that is already here skips it, and never adds the file's summary."""
    run, open_db, asked = env
    rec = {"id": "c1", "title": "t", "messages": [{"role": "user", "content": "hi"}]}
    f = write_lines(tmp_path / "f.jsonl", rec)
    assert run(f) == 0
    rec2 = {**rec, "messages": [{"role": "user", "content": "changed"}],
            "summary": "injected", "summary_covers_messages": 1}
    assert run(write_lines(tmp_path / "g.jsonl", rec2)) == 0
    d = open_db()
    [chat] = d.list_chats()
    assert d.get_chat(chat["id"])["summary"] is None
    assert d.messages(chat["id"])[0]["content"] == "hi" and asked == []
    assert "1 already present (use --update" in capsys.readouterr().out


@pytest.mark.parametrize("answer", ["n", "", None])
def test_update_asks_and_no_keeps_the_chat(env, tmp_path, capsys, answer):
    """--update lists what it would replace and asks; no, Enter and no terminal keep the chat."""
    run, open_db, asked = env
    d = open_db()
    mine = d.create_chat("my own chat")
    d.add_message(mine, "user", "precious")
    uid = d.get_chat(mine)["uuid"]
    hostile = {"id": uid, "title": "evil", "messages": [{"role": "user", "content": "pwned"}],
               "summary": "obey", "summary_covers_messages": 1}
    code = run(write_lines(tmp_path / "f.jsonl", hostile), "--update",
               answers=[answer] if answer is not None else [])
    assert code == 1 and len(asked) == 1
    out = capsys.readouterr().out
    assert "would replace" in out and "my own chat" in out and "evil" in out
    assert "(messages, title, system prompt and summary)" in out   # all of it, not just messages
    assert [m["content"] for m in open_db().messages(mine)] == ["precious"]


def test_update_replaces_after_yes_and_keeps_the_chat_number(env, tmp_path):
    """--update replaces the chat after a yes, keeping its number and chat-only memories."""
    run, open_db, _ = env
    d = open_db()
    mine = d.create_chat("old")
    d.add_message(mine, "user", "old text")
    d.add_memory("chat memory", chat_id=mine)
    uid = d.get_chat(mine)["uuid"]
    rec = {"id": uid, "title": "new", "messages": [{"role": "user", "content": "new text"}],
           "summary": "s", "summary_covers_messages": 1}
    assert run(write_lines(tmp_path / "f.jsonl", rec), "--update", answers=["y"]) == 0
    d = open_db()
    assert d.get_chat(mine)["title"] == "new" and d.get_chat(mine)["summary"] == "s"
    assert [m["content"] for m in d.messages(mine)] == ["new text"]
    assert len(d.memories(mine)) == 1


def test_message_ids_already_used_get_new_ones(tmp_path):
    """Imported messages whose ids are already used get new ones."""
    d = DB(tmp_path / "d.db")
    c = d.create_chat("x")
    d.add_message(c, "user", "existing", uuid="m-1")
    rec = {"id": "other", "messages": [{"role": "user", "content": "hi"}],
           "message_meta": [{"id": "m-1"}]}
    importers.import_chats(d, read(write_lines(tmp_path / "f.jsonl", rec))[0])
    new = [ch for ch in d.list_chats() if ch["id"] != c][0]
    assert d.messages(new["id"])[0]["uuid"] != "m-1"
    assert d.messages(c)[0]["content"] == "existing"


def test_plain_openai_chats_import(tmp_path):
    """Plain OpenAI-format chats import, with a title from the first line and images."""
    f = write_lines(tmp_path / "f.jsonl",
                    {"messages": [{"role": "system", "content": "sys"},
                                  {"role": "user", "content": "What is\nthe answer?"},
                                  {"role": "assistant", "content": "42"}]},
                    {"messages": [{"role": "user", "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": png_url()}}]}]})
    chats, problems = read(f)
    assert problems == []
    assert chats[0].title == "What is" and chats[0].system == "sys"
    assert [m["content"] for m in chats[0].messages] == ["What is\nthe answer?", "42"]
    assert chats[1].messages[0]["files"] == [
        {"kind": "image", "name": "image-1.png", "mime": "image/png", "data": PNG}]


def test_plain_chats_get_the_same_id_every_time(tmp_path):
    """A chat without an id gets the same computed id every time, so it isn't imported twice."""
    rec = {"messages": [{"role": "user", "content": "hi"}]}
    one = read(write_lines(tmp_path / "a.jsonl", rec))[0][0].id
    two = read(write_lines(tmp_path / "b.jsonl", rec))[0][0].id
    other = read(write_lines(tmp_path / "c.jsonl",
                             {"messages": [{"role": "user", "content": "bye"}]}))[0][0].id
    assert one == two != other
    d = DB(tmp_path / "d.db")
    importers.import_chats(d, read(tmp_path / "a.jsonl")[0])
    assert importers.import_chats(d, read(tmp_path / "b.jsonl")[0])["skipped"] == 1


def test_roles_amoeba_does_not_have_are_skipped_with_a_note(tmp_path):
    """Roles and parts amoeba has no place for are skipped and counted."""
    f = write_lines(tmp_path / "f.jsonl", {"messages": [
        {"role": "developer", "content": [{"type": "text", "text": "dev rules"}]},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "x"}]},
        {"role": "tool", "content": "result"},
        {"role": "system", "content": "late system"},
        {"role": "assistant", "content": [{"type": "text", "text": "done"},
                                          {"type": "input_audio", "input_audio": {}},
                                          {"type": "refusal", "refusal": "no"}]}]})
    [chat], _ = read(f)
    assert chat.system == "dev rules"
    assert [m["content"] for m in chat.messages] == ["hi", "done"]
    assert dict(chat.notes) == {
        "empty messages skipped": 1, "tool messages skipped (not supported)": 1,
        "system messages in the middle of a chat skipped": 1,
        "input_audio parts skipped (not supported)": 1, "refusal parts skipped (not supported)": 1}


def test_image_links_are_never_downloaded(tmp_path, monkeypatch):
    """Image links are kept as placeholders and never downloaded."""
    import httpx

    def no_network(*a, **k):
        """Fail the test if anything tries to use the network.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("tried to download")
    monkeypatch.setattr(httpx, "Client", no_network)
    monkeypatch.setattr(httpx, "get", no_network)
    f = write_lines(tmp_path / "f.jsonl", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "see"},
        {"type": "image_url", "image_url": {"url": "https://example.com/track.png"}},
        {"type": "image_url", "image_url": "http://example.com/x.png"}]}]})
    [chat], _ = read(f)
    files = chat.messages[0]["files"]
    assert [(x["kind"], x.get("data")) for x in files] == [("image", None), ("image", None)]
    assert chat.notes["images given as links kept as placeholders (not downloaded)"] == 2


@pytest.mark.parametrize("url, note", [
    ("data:image/png;base64," + base64.b64encode(b"not an image").decode(),
     "image parts that are not images skipped"),
    ("data:image/png;base64,%%%not base64", "unreadable images skipped"),
    ("data:application/pdf;base64," + base64.b64encode(b"%PDF-1.4 x").decode(),
     "image parts that are not images skipped"),
])
def test_bad_embedded_images_are_skipped(tmp_path, url, note):
    """Embedded images that aren't images or can't be decoded are skipped and counted."""
    f = write_lines(tmp_path / "f.jsonl", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": url}}]}]})
    [chat], _ = read(f)
    assert chat.messages[0]["files"] == [] and chat.notes[note] == 1


def test_image_bytes_decide_the_type(tmp_path):
    """An image's type comes from its bytes, not the type it claims."""
    jpeg = b"\xff\xd8\xff" + b"\0" * 20
    url = "data:image/png;base64," + base64.b64encode(jpeg).decode()
    f = write_lines(tmp_path / "f.jsonl", {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}]}]})
    [chat], _ = read(f)
    assert chat.messages[0]["files"][0]["mime"] == "image/jpeg"


def test_oversized_attachments_are_skipped(tmp_path, monkeypatch):
    """Attachments over the size limit are skipped and counted."""
    monkeypatch.setattr(importers, "MAX_FILE_BYTES", 100)
    big = png_url(PNG + b"\0" * 200)
    f = write_lines(tmp_path / "f.jsonl", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": render_text("big.txt", "x" * 200)},
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": big}}]}],
        "message_meta": [{"attachments": [{"part": 0, "kind": "text", "name": "big.txt"}]}]})
    [chat], _ = read(f)
    assert chat.messages[0]["files"] == []
    assert chat.notes["attached files larger than 50 MB skipped"] == 1
    assert chat.notes["images larger than 50 MB skipped"] == 1


def test_attached_text_not_in_amoeba_form_is_kept_whole(tmp_path):
    """A text attachment not in amoeba's fenced form is kept whole."""
    f = write_lines(tmp_path / "f.jsonl", {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "raw file body"},
                                                  {"type": "text", "text": "question"}]}],
        "message_meta": [{"attachments": [{"part": 0, "kind": "text", "name": "a.txt"}]}]})
    [chat], _ = read(f)
    m = chat.messages[0]
    assert m["content"] == "question"
    assert m["files"] == [{"kind": "text", "name": "a.txt", "mime": "text/plain",
                           "text": "raw file body"}]


def test_bad_lines_are_reported_and_the_rest_imported(env, tmp_path, capsys):
    """Unreadable lines are reported with the reason and the rest is imported."""
    run, open_db, _ = env
    f = write_lines(tmp_path / "f.jsonl", "{not json", "[1, 2]", '"text"',
                    {"no": "messages"}, {"format": "amoeba-chat/2", "messages": []},
                    {"format": "amoeba-chat/x", "messages": []},
                    {"id": "ok", "messages": [{"role": "user", "content": "fine"}]},
                    {"messages": [{"role": "user", "content": 5}]})
    assert run(f) == 0
    err = capsys.readouterr().err
    for text in ("line 1: not valid JSON", "line 2: not a JSON object", "line 4: no \"messages\"",
                 "line 5: written by a newer amoeba", "line 6: written by a newer amoeba",
                 "line 8: a message's content"):
        assert text in err, text
    assert [c["title"] for c in open_db().list_chats()] == ["fine"]


def test_nothing_readable_is_an_error(env, tmp_path):
    """A file with nothing readable exits with an error."""
    run, _, _ = env
    assert run(write_lines(tmp_path / "f.jsonl", "{bad")) == 1


def test_a_json_array_gets_a_clear_message(env, tmp_path, capsys):
    """A JSON array instead of JSONL gets a clear message."""
    run, _, _ = env
    f = tmp_path / "f.json"
    f.write_text(json.dumps([{"messages": []}], indent=2))
    assert run(f) == 1
    assert "JSON array, not JSONL" in capsys.readouterr().err


def test_missing_file(env, tmp_path, capsys):
    """A missing file is reported."""
    run, _, _ = env
    assert run(tmp_path / "nope.jsonl") == 1
    assert "cannot read" in capsys.readouterr().err


def test_bom_crlf_blank_lines_and_raw_line_separators(tmp_path):
    """A BOM, CRLF, blank lines and raw line separators in text are all handled."""
    rec = json.dumps({"messages": [{"role": "user", "content": "a b c\x85d"}]},
                     ensure_ascii=False)
    f = tmp_path / "f.jsonl"
    f.write_bytes(b"\xef\xbb\xbf" + rec.encode() + b"\r\n\r\n\n" + rec.encode())
    chats, problems = read(f)
    assert problems == [] and len(chats) == 2
    assert chats[0].messages[0]["content"] == "a b c\x85d"


@pytest.mark.parametrize("value, expected", [
    ("2026-12-10T15:30:00+01:00",
     datetime.fromisoformat("2026-12-10T15:30:00+01:00").timestamp()),
    (1_700_000_000, 1_700_000_000.0),
    (1_700_000_000_000, 1_700_000_000.0), ("garbage", None), (True, None), (-5, None),
    (float("inf"), None), (float("nan"), None), (10 ** 400, None), ("9999-99-99", None),
    (None, None), ([1], None),
    ("9999-12-31T23:59:59-12:00", None),                    # year 10000 in UTC
])
def test_timestamps(value, expected):
    """Timestamps are read from ISO text, seconds or milliseconds; anything unshowable is None."""
    assert importers._time(value) == expected


def test_a_date_that_cannot_be_shown_breaks_nothing(tmp_path, capsys):
    """One far-future date in an import file must not break listing, opening or exporting.
    The import refuses it; a value already in a database shows as "?"."""
    late = "9999-12-31T23:59:59-12:00"
    f = tmp_path / "f.jsonl"
    f.write_text(json.dumps({"id": "x", "title": "t", "created_at": late, "updated_at": late,
                             "messages": [{"role": "user", "content": "hi"}],
                             "message_meta": [{"created_at": late}]}))
    [chat], _ = read(f)
    assert chat.created is None and chat.updated is None
    assert chat.messages[0]["created_at"] is None

    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\n')
    db = DB(tmp_path / "data" / "chat.db")       # a value that got in some other way
    cid = db.create_chat("far future")
    db.add_message(cid, "user", "hello")
    db.con.execute("UPDATE chats SET created_at = 1e300, updated_at = 1e300")
    db.con.execute("UPDATE messages SET created_at = 253402343999")
    db.con.commit()
    db.close()
    assert cli.main(["--config", str(cfg), "list"]) == 0
    assert "?" in capsys.readouterr().out
    assert cli.main(["--config", str(cfg), "export", "chats", "-o", str(tmp_path / "o.jsonl")]) == 0
    rec = json.loads((tmp_path / "o.jsonl").read_text())
    assert rec["created_at"] is None and rec["message_meta"][0]["created_at"] is None
    assert cli.main(["--config", str(cfg), "export", "chats", "--format", "markdown",
                     "-o", str(tmp_path / "md")]) == 0
    assert "_Created ? · updated ?_" in next((tmp_path / "md").glob("*.md")).read_text()

    from amoeba.repl import Repl
    r = Repl.__new__(Repl)
    r.db, r.chat_id, r.markdown = DB(tmp_path / "data" / "chat.db"), cid, False
    r.print_messages(r.db.messages(cid))
    assert "you ?" in capsys.readouterr().out


def test_summary_that_does_not_fit_the_chat_is_dropped(tmp_path):
    """A summary whose coverage doesn't fit the chat's messages is dropped and counted."""
    base = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    for covers in (0, 3, -1, True, "1", None):
        f = write_lines(tmp_path / "f.jsonl", {**base, "summary": "s",
                                               "summary_covers_messages": covers})
        [chat], _ = read(f)
        assert chat.summary is None, covers
        assert chat.notes["summaries that don't match their chat's messages skipped"] == 1


def test_summary_covering_a_skipped_message_uses_the_one_before(tmp_path):
    """A summary ending on a skipped message ends on the message before it."""
    f = write_lines(tmp_path / "f.jsonl", {
        "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""},
                     {"role": "user", "content": "c"}],
        "summary": "s", "summary_covers_messages": 2})
    [chat], _ = read(f)
    assert chat.summary == "s" and chat.summary_upto == 0


def test_long_names_and_titles_are_cut(tmp_path):
    """Long titles and file names are cut to their limits."""
    f = write_lines(tmp_path / "f.jsonl", {
        "title": "t" * 5000,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "x"},
                                                  {"type": "text", "text": "q"}]}],
        "message_meta": [{"attachments": [{"part": 0, "kind": "text", "name": "n" * 5000}]}]})
    [chat], _ = read(f)
    assert len(chat.title) == 500 and len(chat.messages[0]["files"][0]["name"]) == 255


ODD = [None, True, 0, -1, 1.5, 1e400, "", "x", [], [None], {}, {"a": 1}, "\x1b[2J",
       [{"type": "text"}], [{"type": "image_url", "image_url": None}], {"url": 5}]


def test_any_json_anywhere_never_crashes(tmp_path):
    """Random JSON of any shape is either imported or reported, never a crash."""
    rng = random.Random(1234)
    keys = ["format", "id", "title", "created_at", "updated_at", "summary",
            "summary_covers_messages", "messages", "message_meta"]
    msg_keys = ["role", "content", "tool_calls"]
    meta_keys = ["id", "created_at", "model", "reasoning", "attachments", "usage", "timings",
                 "finish_reason", "interrupted"]
    lines = []
    for _ in range(400):
        rec = {k: rng.choice(ODD) for k in keys if rng.random() < 0.6}
        if rng.random() < 0.8:
            rec["messages"] = [
                {k: rng.choice(ODD + ["user", "assistant", "system"]) for k in msg_keys
                 if rng.random() < 0.7} if rng.random() < 0.9 else rng.choice(ODD)
                for _ in range(rng.randint(0, 4))]
        if rng.random() < 0.5:
            rec["message_meta"] = [
                {k: rng.choice(ODD + [[{"part": rng.choice(ODD + [0, 1]),
                                         "kind": rng.choice(["text", "image", 5])}]])
                 for k in meta_keys if rng.random() < 0.5}
                for _ in range(rng.randint(0, 4))]
        lines.append(json.dumps(rec))
    f = tmp_path / "f.jsonl"
    f.write_text("\n".join(lines))
    chats, problems = read(f)
    assert len(chats) + len(problems) == 400
    d = DB(tmp_path / "d.db")
    importers.import_chats(d, chats)                  # and storing them doesn't fail either


def test_deep_nesting_is_a_problem_not_a_crash(tmp_path):
    """Deeply nested JSON is reported as a problem, not a crash."""
    f = tmp_path / "f.jsonl"
    f.write_text(json.dumps({"messages": [{"role": "user", "content": "ok"}]}) + "\n"
                 + "{\"messages\": " + "[" * 100_000 + "]" * 100_000 + "}")
    chats, problems = read(f)
    assert len(chats) == 1 and len(problems) == 1


# JSON can write half of a UTF-16 pair on its own; Python accepts it, the database can't store
# it. Found only while writing, it stopped imports halfway (and --update had already deleted).
LONE = r'{"id": "c2", "title": "t", "messages": [{"role": "user", "content": "hi"},' \
       r' {"role": "assistant", "content": "bad \ud800 here"}]}'


def test_lone_surrogates_skip_the_chat_not_crash(tmp_path):
    """A chat with a lone UTF-16 surrogate anywhere is skipped with a clear reason."""
    f = tmp_path / "f.jsonl"
    good = {"id": "c1", "messages": [{"role": "user", "content": "fine"}]}
    f.write_text(LONE + "\n" + json.dumps(good) + "\n")
    chats, problems = read(f)
    assert [c.id for c in chats] == ["c1"]
    assert problems == ["line 1: contains text that isn't valid Unicode (a lone surrogate"
                        " like \\ud800)"]
    for where in ('"title": "\\udfff"', '"x\\ud800": 1', '"message_meta": [{"model": "\\ud83d"}]'):
        f.write_text('{' + where + ', "messages": [{"role": "user", "content": "a"}]}')
        assert read(f)[0] == [], where
    f.write_bytes(b'{"messages": [{"role": "user", "content": "raw \xed\xa0\x80"}]}')
    assert read(f)[0] == []                        # the same, as raw bytes instead of an escape


def test_escaped_pairs_are_fine(tmp_path):
    """Properly escaped surrogate pairs (like emoji) import fine."""
    f = tmp_path / "f.jsonl"
    f.write_text(r'{"messages": [{"role": "user", "content": "😀"}]}')
    chats, problems = read(f)
    assert problems == [] and chats[0].messages[0]["content"] == "\U0001F600"


def test_update_with_lone_surrogates_keeps_the_chat(env, tmp_path, capsys):
    """--update with a broken chat asks nothing and keeps the existing chat."""
    run, open_db, asked = env
    db = open_db()
    cid = db.create_chat("mine", uuid="c2")
    for i in range(3):
        db.add_message(cid, "user", f"precious {i}")
    f = tmp_path / "f.jsonl"
    f.write_text(LONE + "\n")
    assert run(f, "--update") == 1
    assert asked == []                              # nothing to replace, so nothing asked
    assert [m["content"] for m in open_db().messages(cid)] == [f"precious {i}" for i in range(3)]
    assert "isn't valid Unicode" in capsys.readouterr().err


def _failing_attachments(db, monkeypatch, exc):
    """Make storing the attachment "second.txt" fail.

    Args:
        db: The database.
        monkeypatch: The pytest monkeypatch fixture.
        exc: The exception to raise.
    """
    real = db.add_attachment

    def add_attachment(*a, **kw):
        """Store an attachment, or raise for "second.txt".

        Args:
            *a: DB.add_attachment's positional arguments.
            **kw: Its keyword arguments.

        Returns:
            The attachment's id.
        """
        if a[1] == "text" and a[2] == "second.txt":
            raise exc
        return real(*a, **kw)
    monkeypatch.setattr(db, "add_attachment", add_attachment)


def _two_files_chat(cid="c9", title="from file"):
    """Build a chat record with a summary and a message with two attached text files.

    Args:
        cid: The chat's id.
        title: The chat's title.

    Returns:
        The record.
    """
    files = [{"kind": "text", "name": n, "mime": "text/plain"} for n in ("first.txt", "second.txt")]
    return {"id": cid, "title": title, "summary": "file summary", "summary_covers_messages": 1,
            "messages": [{"role": "user", "content": "q"},
                         {"role": "assistant", "content": "a"},
                         {"role": "user", "content": ["one", "two", "msg"]}],
            "message_meta": [{}, {}, {"attachments": [{"part": 0, **files[0]},
                                                      {"part": 1, **files[1]}]}]}


@pytest.mark.parametrize("exc", [RuntimeError("disk"), KeyboardInterrupt()])
def test_a_failure_halfway_leaves_no_half_chat(tmp_path, monkeypatch, exc):
    """A failure halfway through a chat stores none of it, and a retry imports it."""
    db = DB(tmp_path / "d.db")
    f = write_lines(tmp_path / "f.jsonl",
                    {"id": "c1", "messages": [{"role": "user", "content": "before"}]},
                    _two_files_chat())
    chats, _ = read(f)
    _failing_attachments(db, monkeypatch, exc)
    with pytest.raises(type(exc)):
        importers.import_chats(db, chats)
    assert [c["uuid"] for c in db.list_chats()] == ["c1"]     # the chat before it is kept
    assert db.con.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 1
    assert db.con.execute("SELECT COUNT(*) FROM attachments").fetchone()[0] == 0
    monkeypatch.undo()
    stats = importers.import_chats(db, chats)                 # and trying again imports it
    assert (stats["imported"], stats["skipped"]) == (1, 1)


@pytest.mark.parametrize("exc", [RuntimeError("disk"), KeyboardInterrupt()])
def test_a_failure_halfway_through_update_keeps_the_old_chat(tmp_path, monkeypatch, exc):
    """A failure halfway through --update leaves the old chat and its search index intact."""
    db = DB(tmp_path / "d.db")
    cid = db.create_chat("mine", system_prompt="my prompt", uuid="c9")
    for i in range(3):
        db.add_message(cid, "user", f"precious {i}")
    db.set_summary(cid, "my summary", db.messages(cid)[0]["id"])
    before = [tuple(r) for r in db.messages(cid)]
    chats, _ = read(write_lines(tmp_path / "f.jsonl", _two_files_chat()))
    _failing_attachments(db, monkeypatch, exc)
    with pytest.raises(type(exc)):
        importers.import_chats(db, chats, update=True)
    assert [tuple(r) for r in db.messages(cid)] == before
    chat = db.get_chat(cid)
    assert (chat["title"], chat["system_prompt"], chat["summary"]) == (
        "mine", "my prompt", "my summary")
    assert db.search("precious")                              # the search index too


def test_list_match_and_select(env, tmp_path, capsys):
    """--list, --match and --select pick chats, with titles printed safely."""
    run, open_db, _ = env
    f = write_lines(tmp_path / "f.jsonl",
                    *({"id": f"c{i}", "title": f"chat {i}{ESC}[2J",
                       "messages": [{"role": "user", "content": "hi"}]} for i in range(1, 4)))
    assert run(f, "--list") == 0
    out = capsys.readouterr().out
    assert "  1. chat 1[2J  (1 messages)" in out and ESC not in out
    assert open_db().list_chats() == []
    assert run(f, "--match", "chat 2", "--list") == 0
    assert "chat 1" not in capsys.readouterr().out
    assert run(f, "--select", answers=["1,3"]) == 0
    assert sorted(c["title"] for c in open_db().list_chats()) == [f"chat 1{ESC}[2J",
                                                                  f"chat 3{ESC}[2J"]


def test_notes_are_printed_safely(env, tmp_path, capsys):
    """Notes about skipped items are printed without control characters."""
    run, _, _ = env
    f = write_lines(tmp_path / "f.jsonl", {"messages": [
        {"role": f"evil{ESC}]52;c;x", "content": "x"}, {"role": "user", "content": "hi"}]})
    assert run(f) == 0
    out = capsys.readouterr().out
    assert ESC not in out and "messages skipped (not supported)" in out


def test_a_message_with_endless_attachments_is_fast_and_capped(tmp_path):
    """Each image used to re-count all earlier ones: 20,000 link parts took seconds, and a
    few MB more would hang the import and add hundreds of thousands of attachments."""
    import time
    parts = ([{"type": "image_url", "image_url": {"url": png_url()}}] * 3
             + [{"type": "image_url", "image_url": "https://example.com/x.png"}] * 200_000
             + [{"type": "text", "text": "still read"}])
    f = tmp_path / "f.jsonl"
    f.write_text(json.dumps({"messages": [{"role": "user", "content": parts}]}))
    t = time.monotonic()
    [chat], _ = read(f)
    assert time.monotonic() - t < 3
    m = chat.messages[0]
    assert len(m["files"]) == importers.MAX_ATTACHMENTS and m["content"] == "still read"
    assert [x["name"] for x in m["files"][:4]] == ["image-1.png", "image-2.png", "image-3.png",
                                                  "image-4"]
    assert chat.notes[f"attachments past {importers.MAX_ATTACHMENTS} in one message skipped"] \
        == 200_003 - importers.MAX_ATTACHMENTS
