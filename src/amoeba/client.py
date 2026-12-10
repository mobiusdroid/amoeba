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


def _error_text(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:500] or response.reason_phrase
    return _error_message(data.get("error", data) if isinstance(data, dict) else data)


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
                r = self.http.get("/props")
                if r.status_code == 401:
                    self.props_error = ("server requires an API key: set api_key in the config"
                                        " or AMOEBA_API_KEY")
                elif r.status_code != 200:
                    self.props_error = f"/props returned {r.status_code}: {_error_text(r)}"
                else:
                    props = r.json()
                    if isinstance(props, dict):
                        self._props = props
                    else:
                        self.props_error = ("/props returned an unexpected response; is server_url"
                                            " a llama-server?")
            except httpx.HTTPError as e:
                self.props_error = f"cannot reach {self.cfg.server_url} ({e.__class__.__name__})"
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
                r.read()
                raise ServerError(f"HTTP {r.status_code}: {_error_text(r)}")
            for line in r.iter_lines():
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
                    if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                        yield "reasoning", delta["reasoning_content"]
                    if isinstance(delta.get("content"), str) and delta["content"]:
                        yield "content", delta["content"]
                    if isinstance(choice.get("finish_reason"), str) and choice["finish_reason"]:
                        finish = choice["finish_reason"]
                timings = _numbers(chunk.get("timings")) or timings
                usage = _numbers(chunk.get("usage")) or usage
        yield "done", {"timings": timings, "usage": usage, "finish_reason": finish}
