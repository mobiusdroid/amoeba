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
    """The server answered with an error, or with something that isn't a usable reply."""


def _error_message(err) -> str:
    """Get a readable message from the "error" value of a server's JSON.

    Args:
        err: The error value: an object with a "message", or anything else.

    Returns:
        The message, or the value itself as text, at most 500 characters.
    """
    if isinstance(err, dict):
        message = err.get("message")
        return message if isinstance(message, str) and message else json.dumps(err)[:500]
    return str(err)[:500]


# Size limits on what a server sends. Anything answering at server_url could otherwise send
# an endless body or line and use up all memory. Each limit is far above anything a real
# server sends.
MB = 1024 * 1024
MAX_JSON = 32 * MB
MAX_ERROR = 64 * 1024
MAX_EVENT = 4 * MB
MAX_REPLY = 32_000_000


class TooLarge(ServerError):
    """The server sent more than one of the size limits allows."""


def read_body(response: httpx.Response, limit: int, what: str, cut: bool = False) -> bytes:
    """Read the body of a streamed response, at most `limit` bytes.

    Args:
        response: The streamed response.
        limit: The most bytes to read.
        what: How to name the body in the error, e.g. "/props".
        cut: Return the first `limit` bytes instead of raising, for error messages, where
            the start is enough.

    Returns:
        The body.

    Raises:
        TooLarge: The body is longer than limit and cut is False.
    """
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
    """Get a readable message from the body of an error response.

    Args:
        body: The response body.
        reason: The HTTP reason phrase, used if the body is empty.

    Returns:
        The error's message if the body is JSON, otherwise the start of the body as text.
    """
    try:
        data = json.loads(body)
    except ValueError:
        return body.decode("utf-8", "replace")[:500] or reason
    return _error_message(data.get("error", data) if isinstance(data, dict) else data)


def _lines(response: httpx.Response, limit: int) -> Iterator[str]:
    """Split a streamed response into lines, each at most `limit` bytes.

    Args:
        response: The streamed response.
        limit: The most bytes one line may have.

    Yields:
        Each line as text, without its line ending.

    Raises:
        TooLarge: A line is longer than limit.
    """
    line = bytearray()

    def check():
        """Raise TooLarge if the line being read has grown past the limit."""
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
    """Check whether a JSON value is a finite number (booleans don't count).

    Args:
        value: The value.

    Returns:
        True if it is an int or float that is neither infinite nor NaN.
    """
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _numbers(value) -> dict:
    """Keep only the finite numeric fields of a JSON object.

    Args:
        value: The value from the server; anything that isn't an object gives {}.

    Returns:
        The fields with string keys and finite numeric values.
    """
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if isinstance(k, str) and _is_number(v)}


def _positive_int(value) -> int:
    """Use a JSON value as a positive integer, or 0 if it isn't one.

    Args:
        value: The value.

    Returns:
        value if it is an int above 0 (not a boolean), otherwise 0.
    """
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def is_local(url: str) -> bool:
    """Check whether a URL points at this machine.

    Args:
        url: The URL.

    Returns:
        True for localhost, *.localhost and loopback addresses.
    """
    host = httpx.URL(url).host
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_warned_unencrypted: set[str] = set()


def http_client(url: str, key: str, **kw) -> httpx.Client:
    """Create an httpx client that sends `key` as a bearer token.

    A server on this machine is reached directly, never through an HTTP(S)_PROXY from the
    environment (which would see the key). A key sent unencrypted to another machine gets
    a warning, once per URL: clients are also created by background compaction, where
    a repeat would land in the middle of the input line.

    Args:
        url: The server's base URL.
        key: The API key; "" for none.
        **kw: Further arguments for httpx.Client, such as timeout.

    Returns:
        The client. The caller closes it.
    """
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
    """A connection to llama-server for one session.

    Attributes:
        cfg: The settings the client was created with.
        http: The HTTP client.
        props_error: Why the last /props request failed, or None if it didn't.
    """

    def __init__(self, cfg: Config):
        """Create a client for the server in the config.

        Args:
            cfg: The settings: server_url, api_key, model and sampling are used.
        """
        self.cfg = cfg
        # No read timeout: processing a long prompt on modest hardware can take minutes.
        self.http = http_client(cfg.server_url, cfg.api_key,
                                timeout=httpx.Timeout(10.0, read=None))
        self._props: dict | None = None
        self.props_error: str | None = None

    def close(self):
        """Close the HTTP connection."""
        self.http.close()

    def props(self, refresh: bool = False) -> dict:
        """Get the server's /props, fetched once and then remembered.

        A failure doesn't raise: it gives {} and puts the reason in props_error.

        Args:
            refresh: Fetch them again even if they were fetched already.

        Returns:
            The server's properties, or {} if they couldn't be fetched.
        """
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
        """Get the server's context size.

        Returns:
            The context size in tokens, or 0 if the server doesn't report a usable one.
        """
        p = self.props()
        settings = p.get("default_generation_settings")
        from_settings = settings.get("n_ctx") if isinstance(settings, dict) else None
        return _positive_int(from_settings) or _positive_int(p.get("n_ctx"))

    def vision(self) -> bool | None:
        """Check whether the server's model can read images.

        Returns:
            True or False if the server reports it, None if unknown.
        """
        modalities = self.props().get("modalities")
        if not isinstance(modalities, dict):
            return None
        vision = modalities.get("vision", False)
        return vision if isinstance(vision, bool) else None

    def model_name(self) -> str:
        """Get the name of the model the server runs.

        Returns:
            The server's model alias or the model file's name; the configured model, or "", if
            the server reports neither.
        """
        p = self.props()
        name = next((v for v in (p.get("model_alias"), p.get("model_path"))
                     if isinstance(v, str) and v), "")
        return os.path.basename(name) if name else (self.cfg.model or "")

    def stream_chat(self, messages: list[dict], **extra) -> Iterator[tuple[str, object]]:
        """Send a chat to the server and stream the reply.

        Args:
            messages: The messages, in OpenAI chat format.
            **extra: Further request fields, overriding the configured sampling settings.

        Yields:
            ('progress', dict) while the prompt is processed, ('reasoning', str) and
            ('content', str) pieces of the reply as they arrive, then ('done', dict) with the
            reply's "timings", "usage" and "finish_reason".

        Raises:
            ServerError: The server returned an error.
            TooLarge: An event or the reply passed its size limit.
            httpx.HTTPError: The connection failed.
        """
        body = {
            "messages": messages,
            "stream": True,
            "cache_prompt": True,        # reuse the KV cache for the unchanged prefix
            "return_progress": True,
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
            received = 0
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
