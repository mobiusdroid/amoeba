"""Prompt building: cache safety, image handling, trimming and summaries."""

from __future__ import annotations

import json

from conftest import PNG, add_image_message, add_turns

from amoeba.config import Config
from amoeba.context import (IMAGE_TOKEN_ESTIMATE, Estimator, build, chat_items, gap_count,
                                limits, merge_same_role, message_payload, start_index,
                                system_text, tail_start)

N_CTX = 8192


def dump(messages) -> str:
    """Serialize messages for byte-for-byte comparison.

    Args:
        messages: The messages.

    Returns:
        Their JSON, with sorted keys.
    """
    return json.dumps(messages, sort_keys=True)


def images_in(messages) -> int:
    """Count the images in messages.

    Args:
        messages: The messages.

    Returns:
        The number of image_url parts.
    """
    return sum(1 for m in messages if isinstance(m["content"], list)
               for p in m["content"] if p["type"] == "image_url")


def test_system_text_order_and_parts(db, cfg):
    """The system text is prompt, then memories, then summary; the summary can be left out."""
    cfg.system_prompt = "Be brief."
    chat_id = db.create_chat()
    db.add_memory("likes tea")
    db.set_summary(chat_id, "We talked about tea.", 1)
    text = system_text(cfg, db.get_chat(chat_id), db.memories(chat_id))
    assert text.index("Be brief.") < text.index("- likes tea") < text.index("We talked about tea.")
    assert "Summary" not in system_text(cfg, db.get_chat(chat_id), [], include_summary=False)


def test_chat_system_prompt_overrides_config(db, cfg):
    """A chat's own system prompt, even an empty one, overrides the config's."""
    cfg.system_prompt = "config prompt"
    chat_id = db.create_chat(system_prompt="chat prompt")
    assert system_text(cfg, db.get_chat(chat_id), []) == "chat prompt"
    db.update_chat(chat_id, system_prompt="")          # "" = explicitly no prompt
    assert system_text(cfg, db.get_chat(chat_id), []) == ""


def test_memories_are_scoped_to_their_chat(db):
    """Chat-only memories go only to their chat; global ones go to every chat."""
    a, b = db.create_chat(), db.create_chat()
    db.add_memory("global fact")
    db.add_memory("only for a", chat_id=a)
    assert [m["content"] for m in db.memories(a)] == ["global fact", "only for a"]
    assert [m["content"] for m in db.memories(b)] == ["global fact"]


def test_payload_plain_text(db):
    """A plain message becomes a plain OpenAI message."""
    chat_id = db.create_chat()
    mid = db.add_message(chat_id, "user", "hello")
    assert message_payload(db.messages(chat_id)[0], []) == {"role": "user", "content": "hello"}
    assert mid


def test_payload_text_attachment_comes_before_message(db):
    """A text attachment comes before the message text."""
    chat_id = db.create_chat()
    mid = db.add_message(chat_id, "user", "what is in it?")
    db.add_attachment(mid, "text", "notes.txt", "text/plain", text="file body")
    msg = db.messages(chat_id)[0]
    payload = message_payload(msg, db.attachments_for_chat(chat_id)[mid])
    assert payload["content"].startswith("[Attached file: notes.txt]")
    assert payload["content"].endswith("what is in it?")


def test_payload_image_and_replacement_note(db):
    """An image is sent as a data URL, or replaced by a note when images aren't sent."""
    chat_id = db.create_chat()
    mid = add_image_message(db, chat_id, name="shot.png")
    msg, atts = db.messages(chat_id)[0], db.attachments_for_chat(chat_id)[mid]
    sent = message_payload(msg, atts)
    assert [p["type"] for p in sent["content"]] == ["text", "image_url"]
    assert sent["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    noted = message_payload(msg, atts, send_images=False)
    assert isinstance(noted["content"], str)
    assert "[An image (shot.png) was shown here earlier and is no longer attached" in noted["content"]
    assert noted["content"].endswith("look at this")


def test_payload_missing_image_data(db):
    """An image without data becomes a note saying it is no longer available."""
    chat_id = db.create_chat()
    mid = db.add_message(chat_id, "user", "see image")
    db.add_attachment(mid, "image", "lost.png", "image/png")      # data unavailable
    payload = message_payload(db.messages(chat_id)[0], db.attachments_for_chat(chat_id)[mid])
    assert "was attached here but is no longer available" in payload["content"]


def test_merge_same_role():
    """Consecutive messages from the same role are merged, without changing the input."""
    msgs = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"},
            {"role": "assistant", "content": "c"},
            {"role": "user", "content": "d"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
    out = merge_same_role(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert out[0]["content"] == "a\n\nb"
    assert out[2]["content"] == [{"type": "text", "text": "d"},
                                 {"type": "image_url", "image_url": {"url": "x"}}]
    assert msgs[0]["content"] == "a"      # input not modified


def test_estimator_counts_images_and_calibrates():
    """Token estimates count text and images, and calibration is clamped and needs enough text."""
    est = Estimator()
    assert est.tokens("x" * 330) == 100 + 8
    parts = [{"type": "text", "text": "x" * 33}, {"type": "image_url", "image_url": {"url": ""}}]
    assert est.tokens(parts) == 10 + IMAGE_TOKEN_ESTIMATE + 8
    est.calibrate(chars=4000, images=0, actual_tokens=1000)
    assert est.chars_per_token == 4.0
    est.calibrate(chars=4000, images=0, actual_tokens=100)      # absurd ratio: clamped
    assert est.chars_per_token == 6.0
    est.calibrate(chars=100, images=0, actual_tokens=50)        # too little text: ignored
    assert est.chars_per_token == 6.0


def test_limits():
    """The reply reserve is capped at a quarter; the limit never exceeds the server's context."""
    assert limits(Config(), 8192) == (8192, 2048, 6144)              # reserve capped at 1/4
    assert limits(Config(context_limit=4096, reply_reserve=500), 8192) == (4096, 500, 3596)
    assert limits(Config(context_limit=100_000), 8192)[0] == 8192    # never above the server
    assert limits(Config(), 0)[0] == 8192                            # unknown: fallback


def test_chat_items_skips_system_and_empty_assistant(db):
    """System messages and empty replies aren't sent."""
    chat_id = db.create_chat()
    db.add_message(chat_id, "system", "ignored")
    db.add_message(chat_id, "user", "hi")
    db.add_message(chat_id, "assistant", "   ")
    db.add_message(chat_id, "assistant", "hello")
    assert [it.payload["content"] for it in chat_items(db, chat_id, Estimator())] == ["hi", "hello"]


def _image_chat(db, n_images=3):
    """Create a chat with image messages, each with a reply, and a last question.

    Args:
        db: The database.
        n_images: How many image messages to add.

    Returns:
        The chat's id.
    """
    chat_id = db.create_chat()
    for i in range(n_images):
        add_image_message(db, chat_id, f"image {i}", f"img{i}.png")
        db.add_message(chat_id, "assistant", f"about image {i}")
    db.add_message(chat_id, "user", "and overall?")
    return chat_id


def test_only_latest_image_is_sent_by_default(db):
    """Only the latest image is sent by default; older ones become notes."""
    chat_id = _image_chat(db)
    items = chat_items(db, chat_id, Estimator())
    sent = [i for i, it in enumerate(items) if isinstance(it.payload["content"], list)]
    assert sent == [4]                                   # the third image message
    assert "img0.png" in items[0].payload["content"] and "no longer attached" in items[0].payload["content"]


def test_images_kept_values(db):
    """images_kept sets how many of the latest images are sent."""
    chat_id = _image_chat(db)
    for kept, expected in ((0, 0), (1, 1), (2, 2), (99, 3)):
        items = chat_items(db, chat_id, Estimator(), images_kept=kept)
        assert images_in([it.payload for it in items]) == expected, kept


def test_build_uses_config_images_kept(db):
    """build() uses the config's images_kept."""
    chat_id = _image_chat(db)
    assert build(Config(), db, chat_id, N_CTX, Estimator()).images == 1
    assert build(Config(images_kept=0), db, chat_id, N_CTX, Estimator()).images == 0


def test_new_turn_keeps_prompt_prefix_identical(db, cfg):
    """llama-server reuses its cache only for a byte-identical prefix."""
    cfg.system_prompt = "sys"
    chat_id = db.create_chat()
    db.add_memory("fact")
    add_turns(db, chat_id, 5)
    before = build(cfg, db, chat_id, N_CTX, Estimator()).messages
    add_turns(db, chat_id, 1, start=5)
    after = build(cfg, db, chat_id, N_CTX, Estimator()).messages
    assert dump(after[:len(before)]) == dump(before)
    assert len(after) == len(before) + 2


def test_text_turns_after_an_image_keep_prefix(db, cfg):
    """Text turns after an image keep the earlier prompt identical."""
    chat_id = _image_chat(db, 2)
    before = build(cfg, db, chat_id, N_CTX, Estimator()).messages
    db.add_message(chat_id, "assistant", "overall fine")
    db.add_message(chat_id, "user", "thanks")
    after = build(cfg, db, chat_id, N_CTX, Estimator()).messages
    assert dump(after[:len(before)]) == dump(before)
    assert images_in(after) == 1


def test_new_image_only_changes_prompt_from_previous_image(db, cfg):
    """Sending a new image turns the previous one into a note; everything before the
    previous image message must stay identical."""
    chat_id = _image_chat(db, 2)
    before = build(cfg, db, chat_id, N_CTX, Estimator()).messages
    prev_image_at = next(i for i, m in enumerate(before) if isinstance(m["content"], list))
    db.add_message(chat_id, "assistant", "ok")
    add_image_message(db, chat_id, "new one", "new.png")
    after = build(cfg, db, chat_id, N_CTX, Estimator()).messages
    assert dump(after[:prev_image_at]) == dump(before[:prev_image_at])
    assert images_in(after) == 1 and "new.png" not in json.dumps(after[prev_image_at])
    assert "img1.png" in after[prev_image_at]["content"]


def test_note_text_is_stable(db, cfg):
    """Building the same prompt twice gives identical text."""
    chat_id = _image_chat(db, 2)
    a = build(cfg, db, chat_id, N_CTX, Estimator()).messages
    b = build(cfg, db, chat_id, N_CTX, Estimator()).messages
    assert dump(a) == dump(b)


def small(**kw) -> Config:
    """Create settings with a small context: limit 400, reserve 100, budget 300 tokens.

    Args:
        **kw: Further settings.

    Returns:
        The settings.
    """
    # limit 400, reserve 100 → budget 300 tokens (~990 chars at 3.3 chars/token)
    return Config(context_limit=400, reply_reserve=100, **kw)


def test_overflow_jumps_start_forward_once_and_stays(db):
    """On overflow the start jumps forward once, then stays put while turns fit."""
    chat_id = db.create_chat()
    add_turns(db, chat_id, 8, size=100)                 # ~16 × 40 tokens: overflows 300
    cfg, est = small(), Estimator()
    first = build(cfg, db, chat_id, N_CTX, est)
    assert first.dropped_now > 0 and first.start == first.dropped_now
    assert db.get_chat(chat_id)["context_start_id"] == db.messages(chat_id)[first.start]["id"]
    assert first.est_tokens <= first.budget
    assert first.messages[0]["role"] == "user"          # starts on a user message
    # The next turn fits: the start must not move (otherwise the cache is lost every turn).
    db.add_message(chat_id, "user", "short")
    second = build(cfg, db, chat_id, N_CTX, est)
    assert second.dropped_now == 0 and second.start == first.start
    assert dump(second.messages[:len(first.messages)]) == dump(first.messages)


def test_start_moves_only_when_the_prompt_overflows(db):
    """Over a long chat, every build either keeps the start (prompt stays cacheable) or
    was forced to move it because the prompt no longer fit."""
    chat_id = db.create_chat()
    cfg, est = Config(context_limit=1000, reply_reserve=100), Estimator()   # budget 900
    prev = None
    jumps = 0
    for i in range(40):
        new = add_turns(db, chat_id, 1, size=30, start=i)
        built = build(cfg, db, chat_id, N_CTX, est)
        if prev is not None:
            added = sum(est.tokens(db.messages(chat_id)[-k]["content"]) for k in (1, 2))
            if prev.est_tokens + added <= built.budget:
                assert built.dropped_now == 0, f"turn {i}: start moved although the prompt fit"
                assert dump(built.messages[:len(prev.messages)]) == dump(prev.messages)
            else:
                jumps += 1
        prev = built
        assert built.est_tokens <= built.budget and new
    assert 2 <= jumps <= 8           # a few big jumps over 40 turns, not one per turn


def test_gap_counts_unsummarized_hidden_messages(db):
    """The gap counts hidden messages the summary doesn't cover."""
    chat_id = db.create_chat()
    ids = add_turns(db, chat_id, 8, size=100)
    built = build(small(), db, chat_id, N_CTX, Estimator())
    assert built.gap == built.start                     # nothing summarized yet
    db.set_summary(chat_id, "summary", ids[built.start - 1])
    chat = db.get_chat(chat_id)
    items = chat_items(db, chat_id, Estimator())
    assert gap_count(chat, items, start_index(chat, items)) == 0


def test_summary_sent_only_when_messages_are_hidden(db, cfg):
    """The summary is sent only when some messages are left out."""
    chat_id = db.create_chat()
    ids = add_turns(db, chat_id, 3)
    db.set_summary(chat_id, "SUMMARY TEXT", ids[1])
    built = build(cfg, db, chat_id, N_CTX, Estimator())
    assert "SUMMARY TEXT" not in dump(built.messages)  # everything is sent verbatim anyway
    db.update_chat(chat_id, context_start_id=ids[2])
    built = build(cfg, db, chat_id, N_CTX, Estimator())
    assert built.messages[0]["role"] == "system" and "SUMMARY TEXT" in built.messages[0]["content"]
    assert built.messages[1]["content"].startswith("question 1")


def test_extra_user_is_appended_and_merged(db, cfg):
    """An extra user message is appended, merged with a pending user message."""
    chat_id = db.create_chat()
    add_turns(db, chat_id, 2)
    built = build(cfg, db, chat_id, N_CTX, Estimator(), extra_user="INSTRUCTION")
    assert built.messages[-1] == {"role": "user", "content": "INSTRUCTION"}
    db.add_message(chat_id, "user", "pending question")
    built = build(cfg, db, chat_id, N_CTX, Estimator(), extra_user="INSTRUCTION")
    assert built.messages[-1]["content"] == "pending question\n\nINSTRUCTION"


def test_oversized_single_message_gets_a_note(db):
    """A single message larger than the budget gets a note."""
    chat_id = db.create_chat()
    db.add_message(chat_id, "user", "x" * 5000)
    built = build(small(), db, chat_id, N_CTX, Estimator())
    assert built.notes and "over the" in built.notes[0]


def test_tail_start_rules(db):
    """tail_start keeps the last user message and starts on a user message."""
    chat_id = db.create_chat()
    add_turns(db, chat_id, 4)
    items = chat_items(db, chat_id, Estimator())
    assert tail_start(items, 10**6) == 0
    i = tail_start(items, 0)
    assert i == len(items) - 2 and items[i].msg["role"] == "user"   # always the last user message
    i = tail_start(items, items[-1].cost + items[-2].cost + items[-3].cost)
    assert items[i].msg["role"] == "user"
    assert tail_start(items, 10**6, earliest=2) == 2
    assert tail_start(items, 10**6, earliest=3) == 4    # item 3 is a reply: next user message


def test_start_index(db):
    """start_index finds the start message, keeping the last one if the start is past the end."""
    chat_id = db.create_chat()
    ids = add_turns(db, chat_id, 2)
    items = chat_items(db, chat_id, Estimator())
    assert start_index(db.get_chat(chat_id), items) == 0
    db.update_chat(chat_id, context_start_id=ids[2])
    assert start_index(db.get_chat(chat_id), items) == 2
    db.update_chat(chat_id, context_start_id=ids[-1] + 100)   # past the end: keep the last one
    assert start_index(db.get_chat(chat_id), items) == len(items) - 1


def test_image_bytes_reach_payload_unchanged(db, cfg):
    """Image bytes reach the request unchanged."""
    import base64
    chat_id = db.create_chat()
    add_image_message(db, chat_id)
    url = build(cfg, db, chat_id, N_CTX, Estimator()).messages[-1]["content"][1]["image_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]) == PNG
