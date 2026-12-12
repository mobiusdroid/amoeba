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
    """Build the system message: system prompt, then memories, then the summary.

    Args:
        cfg: The settings; its system_prompt is used if the chat has none of its own.
        chat: The chat's database row.
        memories: The memory rows to include.
        include_summary: Whether to add the chat's summary, if it has one.

    Returns:
        The parts that aren't empty, separated by blank lines; "" if there are none.
    """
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
    """Turn one stored message and its attachments into an OpenAI-style message.

    Text attachments come before the message text; a missing image becomes a short note.

    Args:
        msg: The message's database row.
        attachments: The message's attachment rows.
        send_images: Whether images are sent; if False they are replaced by a fixed note
            (see chat_items).

    Returns:
        The message, with plain text content, or a list of parts if it has images.
    """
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
    """Turn message content into a list of parts.

    Args:
        content: A string or a list of parts.

    Returns:
        The parts; a string becomes a single text part.
    """
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def merge_same_role(messages: list[dict]) -> list[dict]:
    """Merge consecutive messages from the same role into one.

    Many chat templates require user/assistant alternation. Text is joined with a blank
    line; content with images is joined as parts. The input is not modified.

    Args:
        messages: The messages, in OpenAI chat format.

    Returns:
        The merged messages.
    """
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
    """Count the characters and images in message content.

    Args:
        content: A string or a list of parts.

    Returns:
        The number of text characters and the number of images.
    """
    if isinstance(content, str):
        return len(content), 0
    chars = sum(len(p.get("text", "")) for p in content if p.get("type") == "text")
    images = sum(1 for p in content if p.get("type") == "image_url")
    return chars, images


@dataclass
class Estimator:
    """Rough token estimate, calibrated from the server's real prompt token counts.

    Attributes:
        chars_per_token: How many characters of text make one token.
    """
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN

    def tokens(self, content) -> int:
        """Estimate how many tokens message content takes.

        Args:
            content: A string or a list of parts.

        Returns:
            The estimate: text by chars_per_token, IMAGE_TOKEN_ESTIMATE per image, plus 8 for
            the message's framing.
        """
        chars, images = _text_len(content)
        return int(chars / self.chars_per_token) + images * IMAGE_TOKEN_ESTIMATE + 8

    def calibrate(self, chars: int, images: int, actual_tokens: int):
        """Adjust chars_per_token from a prompt's real token count.

        Prompts with 2000 characters or fewer are ignored, and the ratio is kept between 1.5
        and 6 characters per token.

        Args:
            chars: The prompt's text characters.
            images: The prompt's images.
            actual_tokens: The prompt's size in tokens as the server counted it.
        """
        text_tokens = actual_tokens - images * IMAGE_TOKEN_ESTIMATE
        if chars > 2000 and text_tokens > 0:
            self.chars_per_token = min(6.0, max(1.5, chars / text_tokens))


@dataclass
class Item:
    """One message ready to send, with its estimated cost.

    Attributes:
        msg: The message's database row.
        payload: The message in OpenAI chat format.
        cost: The estimated tokens it takes.
    """

    msg: object
    payload: dict
    cost: int


def chat_items(db: DB, chat_id: int, est: Estimator, images_kept: int = 1) -> list[Item]:
    """Turn a chat's user and assistant messages into items ready to send.

    Empty assistant messages are skipped. Only the images_kept most recent messages with
    images send them. Older images become a short text note: the vision encoder may run on
    the CPU (~a minute per image), and every image in the prompt is re-encoded whenever the
    server's cache is lost (restart, compaction of a gap, another slot). The note text is
    fixed, so the prompt stays cache-friendly.

    Args:
        db: The database.
        chat_id: The chat.
        est: The token estimator.
        images_kept: How many recent messages with images send them.

    Returns:
        The items, oldest first.
    """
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
    """Work out the context size and how it is split between prompt and reply.

    Args:
        cfg: The settings: context_limit and reply_reserve are used.
        n_ctx: The server's context size; 0 if unknown.

    Returns:
        The context limit, the tokens reserved for the reply (at most a quarter of it), and
        the budget for the prompt.
    """
    limit = cfg.context_limit or n_ctx or FALLBACK_CONTEXT
    if n_ctx:
        limit = min(limit, n_ctx)
    reserve = min(cfg.reply_reserve, limit // 4)
    return limit, reserve, limit - reserve


def start_index(chat, items: list[Item]) -> int:
    """Find the index of the chat's first verbatim message among its items.

    Args:
        chat: The chat's database row; its context_start_id is used.
        items: The chat's items, from chat_items.

    Returns:
        The index of the first item at or after context_start_id; 0 if the chat has no start
        set, and the last item if the start is past the end.
    """
    if not chat["context_start_id"] or not items:
        return 0
    return next((i for i, it in enumerate(items) if it.msg["id"] >= chat["context_start_id"]),
                len(items) - 1)


def tail_start(items: list[Item], max_tokens: int, earliest: int = 0) -> int:
    """Find where a verbatim tail of at most max_tokens begins.

    The tail always keeps the last user message, and starts on a user message.

    Args:
        items: The chat's items.
        max_tokens: The most tokens the tail may take.
        earliest: The tail may not start before this index.

    Returns:
        The index the tail starts at.
    """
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
    """Count the messages that are neither covered by the summary nor sent verbatim.

    Args:
        chat: The chat's database row; its summary_upto_id is used.
        items: The chat's items.
        start: The index of the first verbatim item.

    Returns:
        How many items before start come after the last one the summary covers.
    """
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
    """Assemble the prompt for the next request.

    If the history no longer fits the budget, the start jumps forward and is saved to the
    chat, so following turns keep the same prefix.

    Args:
        cfg: The settings.
        db: The database.
        chat_id: The chat.
        n_ctx: The server's context size; 0 if unknown.
        est: The token estimator.
        extra_user: A user message to append at the end without storing it, or None.
        budget: Overrides the usual prompt budget (compaction knows its own output size).

    Returns:
        The prompt with its size and the numbers behind it.
    """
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
