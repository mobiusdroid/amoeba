"""Turning stored chats into API messages, and fitting them into the context window.

Cache-friendliness is the main goal here: llama-server can reuse its KV cache only for
the part of the prompt that is byte-identical to the previous request. So the prompt is
always [system prompt + memories + summary] + [history from a fixed starting message] +
[new turn]. When history outgrows the context, the starting point jumps forward in one
big step and then stays put, rather than sliding one message per turn, which would
invalidate the cache on every request.

Messages before the starting point reach the model only through the chat's summary
(see compaction.py). A "gap" means messages that are neither in the summary nor sent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from amoeba.attachments import data_url, render_text
from amoeba.config import Config
from amoeba.db import DB

IMAGE_TOKEN_ESTIMATE = 800
DEFAULT_CHARS_PER_TOKEN = 3.3
FALLBACK_CONTEXT = 8192
OVERFLOW_TARGET = 0.7


def system_text(cfg: Config, chat, memories, include_summary: bool = True) -> str:
    parts = []
    prompt = chat["system_prompt"] if chat["system_prompt"] is not None else cfg.system_prompt
    if prompt and prompt.strip():
        parts.append(prompt.strip())
    if memories:
        lines = "\n".join(f"- {m['content'].strip()}" for m in memories)
        parts.append("Things you remember about the user from previous conversations:\n" + lines)
    if include_summary and chat["summary"]:
        parts.append("Summary of the earlier part of this conversation (older messages are not"
                     " shown in full):\n" + chat["summary"].strip())
    return "\n\n".join(parts)


def message_payload(msg, attachments, send_images: bool = True) -> dict:
    """One stored message (+ its attachments) as an OpenAI-style message. With
    send_images=False, images are replaced by a fixed note (see chat_items)."""
    prefix, images = [], []
    for a in attachments:
        if a["kind"] == "text":
            prefix.append(render_text(a["name"], a["text"] or ""))
        elif a["kind"] == "image":
            if a["data"] and not send_images:
                prefix.append(f"[An image ({a['name']}) was shown here earlier and is no longer"
                              " attached; rely on what was said about it]")
            elif a["data"]:
                images.append(data_url(a["mime"], a["data"]))
            else:
                prefix.append(f"[An image ({a['name']}) was attached here but is no longer available]")
    text = "\n\n".join(prefix + [msg["content"]]) if prefix else msg["content"]
    if images:
        content = [{"type": "text", "text": text}]
        content += [{"type": "image_url", "image_url": {"url": u}} for u in images]
    else:
        content = text
    return {"role": msg["role"], "content": content}


def _parts(content) -> list:
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def merge_same_role(messages: list[dict]) -> list[dict]:
    """Many chat templates require user/assistant alternation; merge consecutive same-role turns."""
    out: list[dict] = []
    for m in messages:
        if out and out[-1]["role"] == m["role"]:
            prev = out[-1]
            if isinstance(prev["content"], str) and isinstance(m["content"], str):
                prev["content"] = prev["content"] + "\n\n" + m["content"]
            else:
                prev["content"] = _parts(prev["content"]) + _parts(m["content"])
        else:
            out.append(dict(m))
    return out


def _text_len(content) -> tuple[int, int]:
    if isinstance(content, str):
        return len(content), 0
    chars = sum(len(p.get("text", "")) for p in content if p.get("type") == "text")
    images = sum(1 for p in content if p.get("type") == "image_url")
    return chars, images


@dataclass
class Estimator:
    """Rough token estimate, calibrated from the server's real prompt token counts."""
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN

    def tokens(self, content) -> int:
        chars, images = _text_len(content)
        return int(chars / self.chars_per_token) + images * IMAGE_TOKEN_ESTIMATE + 8

    def calibrate(self, chars: int, images: int, actual_tokens: int):
        text_tokens = actual_tokens - images * IMAGE_TOKEN_ESTIMATE
        if chars > 2000 and text_tokens > 0:
            self.chars_per_token = min(6.0, max(1.5, chars / text_tokens))


@dataclass
class Item:
    msg: object
    payload: dict
    cost: int


def chat_items(db: DB, chat_id: int, est: Estimator, images_kept: int = 1) -> list[Item]:
    """Only the images_kept most recent messages with images send them. Older images become
    a short text note: the vision encoder may run on the CPU (~a minute per image), and every
    image in the prompt is re-encoded whenever the server's cache is lost (restart, compaction
    of a gap, another slot). The note text is fixed, so the prompt stays cache-friendly."""
    attachments = db.attachments_for_chat(chat_id)
    msgs = [m for m in db.messages(chat_id) if m["role"] in ("user", "assistant")
            and not (m["role"] == "assistant" and not m["content"].strip())]
    # (empty assistant messages are e.g. failed generations imported from other tools)
    with_images = [m["id"] for m in msgs
                   if any(a["kind"] == "image" and a["data"] for a in attachments.get(m["id"], []))]
    keep = set(with_images[-images_kept:]) if images_kept > 0 else set()
    items = []
    for m in msgs:
        payload = message_payload(m, attachments.get(m["id"], []), send_images=m["id"] in keep)
        items.append(Item(m, payload, est.tokens(payload["content"])))
    return items


def limits(cfg: Config, n_ctx: int) -> tuple[int, int, int]:
    """(context limit, tokens reserved for the reply, budget for the prompt)."""
    limit = cfg.context_limit or n_ctx or FALLBACK_CONTEXT
    if n_ctx:
        limit = min(limit, n_ctx)
    reserve = min(cfg.reply_reserve, limit // 4)
    return limit, reserve, limit - reserve


def start_index(chat, items: list[Item]) -> int:
    if not chat["context_start_id"] or not items:
        return 0
    return next((i for i, it in enumerate(items) if it.msg["id"] >= chat["context_start_id"]),
                len(items) - 1)


def tail_start(items: list[Item], max_tokens: int, earliest: int = 0) -> int:
    """Index where a verbatim tail of at most max_tokens begins (always keeps the last
    user message, and starts on a user message)."""
    i, total = len(items), 0
    while i > earliest and total + items[i - 1].cost <= max_tokens:
        i -= 1
        total += items[i].cost
    last_user = max((j for j, it in enumerate(items) if it.msg["role"] == "user"), default=0)
    i = min(i, last_user)
    while i < last_user and items[i].msg["role"] != "user":
        i += 1
    return max(i, earliest)


def gap_count(chat, items: list[Item], start: int) -> int:
    """Messages that are neither covered by the summary nor sent verbatim."""
    upto = chat["summary_upto_id"] or 0
    return sum(1 for it in items[:start] if it.msg["id"] > upto)


@dataclass
class Built:
    """The prompt built for one turn, with the numbers behind it.

    Attributes:
        messages: The messages to send to the server.
        limit: The context size used, in tokens.
        budget: The tokens available for the prompt.
        reserve: The tokens kept free for the reply.
        est_tokens: The estimated size of the prompt in tokens.
        start: The index of the first message sent word for word.
        hidden: How many messages come before the start, sent only as the summary, if any.
        gap: How many messages before the start the summary doesn't cover.
        dropped_now: How many messages were newly cut from the front on this call.
        chars: How many characters the prompt has.
        images: How many images the prompt has.
        notes: Warnings to show the user about this prompt.
    """

    messages: list[dict]
    limit: int
    budget: int
    reserve: int
    est_tokens: int
    start: int = 0
    hidden: int = 0
    gap: int = 0
    dropped_now: int = 0
    chars: int = 0
    images: int = 0
    notes: list[str] = field(default_factory=list)


def build(cfg: Config, db: DB, chat_id: int, n_ctx: int, est: Estimator,
          extra_user: str | None = None, budget: int | None = None) -> Built:
    """Assemble the prompt. extra_user appends a (not stored) user message at the end;
    budget overrides the usual prompt budget (compaction knows its own output size)."""
    chat = db.get_chat(chat_id)
    sys_text = system_text(cfg, chat, db.memories(chat_id))
    items = chat_items(db, chat_id, est, cfg.images_kept)
    limit, reserve, default_budget = limits(cfg, n_ctx)
    budget = budget or default_budget
    sys_cost = est.tokens(sys_text) if sys_text else 0
    extra_cost = est.tokens(extra_user) if extra_user else 0

    start = start_index(chat, items)
    total = sys_cost + extra_cost + sum(it.cost for it in items[start:])
    dropped = 0
    if total > budget and len(items) > 1:
        new_start = tail_start(items, int(budget * OVERFLOW_TARGET) - sys_cost - extra_cost, start)
        dropped = new_start - start
        start = new_start
        total = sys_cost + extra_cost + sum(it.cost for it in items[start:])
        db.update_chat(chat_id, context_start_id=items[start].msg["id"])

    if start == 0 and chat["summary"]:
        # Everything is sent verbatim, so the summary would only repeat it.
        sys_text = system_text(cfg, chat, db.memories(chat_id), include_summary=False)
        total -= sys_cost - (est.tokens(sys_text) if sys_text else 0)
    payload = [{"role": "system", "content": sys_text}] if sys_text else []
    tail = [it.payload for it in items[start:]]
    if extra_user:
        tail.append({"role": "user", "content": extra_user})
    payload += merge_same_role(tail)
    chars = images = 0
    for m in payload:
        c, n = _text_len(m["content"])
        chars += c
        images += n
    built = Built(payload, limit, budget, reserve, total, start, start,
                  gap_count(chat, items, start), dropped, chars, images)
    if total > budget:
        built.notes.append(f"the latest message alone is ~{total:,} tokens, over the {budget:,}-token budget")
    return built
