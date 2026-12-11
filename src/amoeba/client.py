"""Minimal streaming client for llama-server's OpenAI-compatible API."""

from __future__ import annotations

import ipaddress
import json
import math
import os
import sys
from collections.abc import Iterator

import httpx

from amoeba.config import Config


class ServerError(Exception):
    pass


def _error_message(err) -> str:
    if isinstance(err, dict):
        message = err.get("message")
        return message if isinstance(message, str) and message else json.dumps(err)[:500]
    return str(err)[:500]


# Size limits on what a server sends. Anything answering at server_url (or a URL given to
# --to-openwebui) could otherwise send an endless body or line and use up all memory. Each
# limit is far above anything a real server sends.
MB = 1024 * 1024
MAX_JSON = 32 * MB        # /props, Open WebUI's memory list
MAX_ERROR = 64 * 1024     # the body of an error response (only 500 characters are shown)
MAX_EVENT = 4 * MB        # one streamed event: a llama-server event holds a token or two
MAX_REPLY = 32_000_000    # characters of one reply plus its reasoning (millions of tokens)


class TooLarge(ServerError):
    pass


def read_body(response: httpx.Response, limit: int, what: str, cut: bool = False) -> bytes:
    """The body of a streamed response, at most `limit` bytes: longer raises TooLarge, or
    with cut=True is cut short (for error messages, where the start is enough)."""
    length = response.headers.get("content-length", "")
    if not cut and length.isdigit() and int(length) > limit:
        raise TooLarge(f"{what} is larger than {limit // MB} MB; not reading it")
    body = bytearray()
    for chunk in response.iter_bytes():
        body += chunk
        if len(body) > limit:
            if cut:
                return bytes(body[:limit])
            raise TooLarge(f"{what} is larger than {limit // MB} MB; stopped reading it")
    return bytes(body)


def _error_text(body: bytes, reason: str) -> str:
    try:
        data = json.loads(body)
    except ValueError:
        return body.decode("utf-8", "replace")[:500] or reason
    return _error_message(data.get("error", data) if isinstance(data, dict) else data)


def _lines(response: httpx.Response, limit: int) -> Iterator[str]:
    """The lines of a streamed response, each at most `limit` bytes (else TooLarge)."""
    line = bytearray()

    def check():
        if len(line) > limit:
            raise TooLarge(f"the server sent an event larger than {limit // MB} MB;"
                           " stopped reading the reply")

    for chunk in response.iter_bytes():
        *ended, rest = chunk.split(b"\n")
        for part in ended:
            line += part
            check()
            yield line.rstrip(b"\r").decode("utf-8", "replace")
            line = bytearray()
        line += rest
        check()
    if line:
        yield line.rstrip(b"\r").decode("utf-8", "replace")


# The server's JSON is checked before use: anything answering at server_url (a wrong port,
# a proxy, a misbehaving server) must not be able to crash amoeba with an unexpected shape.
def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _numbers(value) -> dict:
    """The finite numeric fields of a JSON object (an empty dict for anything else)."""
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if isinstance(k, str) and _is_number(v)}


def _positive_int(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def is_local(url: str) -> bool:
    """True if the URL points at this machine."""
    host = httpx.URL(url).host
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_warned_unencrypted: set[str] = set()


def http_client(url: str, key: str, **kw) -> httpx.Client:
    """An httpx client that sends `key` as a bearer token.

    A server on this machine is reached directly, never through an HTTP(S)_PROXY from the
    environment (which would see the key). A key sent unencrypted to another machine gets
    a warning, once per URL: clients are also created by background compaction, where
    a repeat would land in the middle of the input line."""
    local = is_local(url)
    if key and not local and httpx.URL(url).scheme == "http" and url not in _warned_unencrypted:
        _warned_unencrypted.add(url)
        print(f"amoeba: warning: the API key is sent unencrypted to {url}; use https:// for"
              " a server on another machine", file=sys.stderr)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    # Uncompressed, so the size limits above measure what is actually held in memory
    # (a small compressed body can unpack to gigabytes).
    headers["Accept-Encoding"] = "identity"
    return httpx.Client(base_url=url, headers=headers, trust_env=not local, **kw)


class Client:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        # No read timeout: processing a long prompt on modest hardware can take minutes.
        self.http = http_client(cfg.server_url, cfg.api_key,
                                timeout=httpx.Timeout(10.0, read=None))
        self._props: dict | None = None
        self.props_error: str | None = None

    def close(self):
        self.http.close()

    # -- server info -------------------------------------------------------
    def props(self, refresh: bool = False) -> dict:
        if self._props is None or refresh:
            self._props, self.props_error = {}, None
            try:
                with self.http.stream("GET", "/props") as r:
                    if r.status_code == 401:
                        self.props_error = ("server requires an API key: set api_key in the"
                                            " config or AMOEBA_API_KEY")
                    elif r.status_code != 200:
                        body = read_body(r, MAX_ERROR, "the error", cut=True)
                        self.props_error = (f"/props returned {r.status_code}: "
                                            f"{_error_text(body, r.reason_phrase)}")
                    else:
                        props = json.loads(read_body(r, MAX_JSON, "/props"))
                        if isinstance(props, dict):
                            self._props = props
                        else:
                            self.props_error = ("/props returned an unexpected response; is"
                                                " server_url a llama-server?")
            except httpx.HTTPError as e:
                self.props_error = f"cannot reach {self.cfg.server_url} ({e.__class__.__name__})"
            except TooLarge as e:
                self.props_error = str(e)
            except ValueError:
                self.props_error = "/props returned invalid JSON"
        return self._props

    def n_ctx(self) -> int:
        """The server's context size, or 0 if it doesn't report a usable one."""
        p = self.props()
        settings = p.get("default_generation_settings")
        from_settings = settings.get("n_ctx") if isinstance(settings, dict) else None
        return _positive_int(from_settings) or _positive_int(p.get("n_ctx"))

    def vision(self) -> bool | None:
        """True/False if the server reports it, None if unknown."""
        modalities = self.props().get("modalities")
        if not isinstance(modalities, dict):
            return None
        vision = modalities.get("vision", False)
        return vision if isinstance(vision, bool) else None

    def model_name(self) -> str:
        p = self.props()
        name = next((v for v in (p.get("model_alias"), p.get("model_path"))
                     if isinstance(v, str) and v), "")
        return os.path.basename(name) if name else (self.cfg.model or "")

    # -- chat --------------------------------------------------------------
    def stream_chat(self, messages: list[dict], **extra) -> Iterator[tuple[str, object]]:
        """Yield ('progress', dict), ('reasoning', str), ('content', str), then ('done', dict)."""
        body = {
            "messages": messages,
            "stream": True,
            "cache_prompt": True,        # reuse the KV cache for the unchanged prefix
            "return_progress": True,     # prompt-processing progress events
            "stream_options": {"include_usage": True},
            **self.cfg.sampling,
            **extra,
        }
        if self.cfg.model:
            body["model"] = self.cfg.model
        timings = usage = finish = None
        with self.http.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                body = read_body(r, MAX_ERROR, "the error", cut=True)
                raise ServerError(f"HTTP {r.status_code}: {_error_text(body, r.reason_phrase)}")
            received = 0                 # characters of reply and reasoning so far
            for line in _lines(r, MAX_EVENT):
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if "error" in chunk:
                    raise ServerError(_error_message(chunk["error"]))
                progress = _numbers(chunk.get("prompt_progress"))
                if progress:
                    yield "progress", progress
                choices = chunk.get("choices")
                for choice in choices if isinstance(choices, list) else []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta")
                    delta = delta if isinstance(delta, dict) else {}
                    for key, kind in (("reasoning_content", "reasoning"), ("content", "content")):
                        piece = delta.get(key)
                        if isinstance(piece, str) and piece:
                            received += len(piece)
                            if received > MAX_REPLY:
                                # What arrived so far is kept, as after any error mid-reply.
                                raise TooLarge(f"the reply passed {MAX_REPLY:,} characters;"
                                               " stopped reading it")
                            yield kind, piece
                    if isinstance(choice.get("finish_reason"), str) and choice["finish_reason"]:
                        finish = choice["finish_reason"]
                timings = _numbers(chunk.get("timings")) or timings
                usage = _numbers(chunk.get("usage")) or usage
        yield "done", {"timings": timings, "usage": usage, "finish_reason": finish}
