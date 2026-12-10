"""Minimal streaming client for llama-server's OpenAI-compatible API."""

from __future__ import annotations

import ipaddress
import json
import os
import sys
from collections.abc import Iterator

import httpx

from amoeba.config import Config


class ServerError(Exception):
    pass


def _error_text(response: httpx.Response) -> str:
    try:
        data = response.json()
        err = data.get("error", data)
        if isinstance(err, dict):
            return err.get("message") or json.dumps(err)
        return str(err)
    except ValueError:
        return response.text[:500] or response.reason_phrase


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
                    self._props = r.json()
            except httpx.HTTPError as e:
                self.props_error = f"cannot reach {self.cfg.server_url} ({e.__class__.__name__})"
            except ValueError:
                self.props_error = "/props returned invalid JSON"
        return self._props

    def n_ctx(self) -> int:
        p = self.props()
        return int(p.get("default_generation_settings", {}).get("n_ctx") or p.get("n_ctx") or 0)

    def vision(self) -> bool | None:
        """True/False if the server reports it, None if unknown."""
        modalities = self.props().get("modalities")
        return None if modalities is None else bool(modalities.get("vision"))

    def model_name(self) -> str:
        p = self.props()
        name = p.get("model_alias") or p.get("model_path") or ""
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
                if "error" in chunk:
                    err = chunk["error"]
                    raise ServerError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
                if chunk.get("prompt_progress"):
                    yield "progress", chunk["prompt_progress"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content"):
                        yield "reasoning", delta["reasoning_content"]
                    if delta.get("content"):
                        yield "content", delta["content"]
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
                if chunk.get("usage"):
                    usage = chunk["usage"]
        yield "done", {"timings": timings, "usage": usage, "finish_reason": finish}
