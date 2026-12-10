"""Whatever answers at server_url (a wrong port, a proxy, a misbehaving server) must not
be able to crash amoeba with JSON of an unexpected shape."""

from __future__ import annotations

import json

import httpx
import pytest

from amoeba.client import Client, ServerError
from amoeba.config import Config
from amoeba.repl import Repl


def client_for(handler) -> Client:
    c = Client(Config())
    c.http.close()
    c.http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")
    return c


def props_client(body: str) -> Client:
    return client_for(lambda req: httpx.Response(
        200, text=body, headers={"content-type": "application/json"}))


def stream_client(*events: str) -> Client:
    body = "".join(f"data: {e}\n\n" for e in events) + "data: [DONE]\n\n"
    return client_for(lambda req: httpx.Response(
        200, text=body, headers={"content-type": "text/event-stream"}))


BAD_PROPS = [
    "[1, 2]",
    '"text"',
    "null",
    '{"n_ctx": "abc"}',
    '{"n_ctx": true}',
    '{"n_ctx": -5}',
    '{"n_ctx": 1e400}',
    '{"default_generation_settings": []}',
    '{"default_generation_settings": {"n_ctx": [8192]}}',
    '{"modalities": "yes"}',
    '{"modalities": {"vision": "false"}}',
    '{"model_alias": 5, "model_path": ["x"]}',
]


@pytest.mark.parametrize("body", BAD_PROPS)
def test_bad_props_never_raise(body):
    c = props_client(body)
    assert c.n_ctx() == 0
    assert c.vision() in (None, False)
    assert c.model_name() == ""


def test_non_object_props_is_reported():
    c = props_client("[1, 2]")
    c.props()
    assert c.props_error and "unexpected response" in c.props_error


def test_good_props_still_read():
    c = props_client(json.dumps({"default_generation_settings": {"n_ctx": 8192},
                                 "modalities": {"vision": True},
                                 "model_alias": "/models/qwen.gguf"}))
    assert (c.n_ctx(), c.vision(), c.model_name()) == (8192, True, "qwen.gguf")
    assert props_client('{"n_ctx": 4096, "modalities": {}}').n_ctx() == 4096
    assert props_client('{"modalities": {}}').vision() is False


@pytest.mark.parametrize("body", BAD_PROPS)
def test_banner_survives_bad_props(body, capsys):
    r = Repl.__new__(Repl)
    r.cfg, r.client = Config(), props_client(body)
    r.show_chat = lambda last=2: None
    r.banner()
    assert "server context 0" in capsys.readouterr().out or r.client.props_error


def test_stream_skips_malformed_chunks():
    c = stream_client(
        "[1, 2]",
        '"just a string"',
        '{"choices": "nope"}',
        '{"choices": [5, {"delta": "x"}, {"delta": {"content": 7, "reasoning_content": []}}]}',
        '{"prompt_progress": "half", "timings": [1], "usage": "lots"}',
        '{"prompt_progress": {"processed": "1", "total": NaN}}',
        '{"choices": [{"delta": {"content": "ok"}, "finish_reason": 3}]}',
        '{"choices": [{"delta": {}, "finish_reason": "stop"}],'
        ' "timings": {"prompt_n": 5, "cache_n": "x", "prompt_ms": Infinity}}',
    )
    events = list(c.stream_chat([{"role": "user", "content": "hi"}]))
    assert events == [("content", "ok"),
                      ("done", {"timings": {"prompt_n": 5}, "usage": None, "finish_reason": "stop"})]


def test_stream_progress_keeps_numbers():
    c = stream_client('{"prompt_progress": {"processed": 10, "total": 20, "cache": "x"}}')
    assert list(c.stream_chat([]))[0] == ("progress", {"processed": 10, "total": 20})


@pytest.mark.parametrize("err, expected", [
    ('{"message": "context too long"}', "context too long"),
    ('{"message": 5}', '{"message": 5}'),
    ('[1, 2]', "[1, 2]"),
    ('"boom"', "boom"),
])
def test_stream_errors_become_server_errors(err, expected):
    c = stream_client(f'{{"error": {err}}}')
    with pytest.raises(ServerError) as e:
        list(c.stream_chat([]))
    assert str(e.value) == expected


@pytest.mark.parametrize("body, expected", [
    ('{"error": {"message": "bad key"}}', "bad key"),
    ('[1, 2]', "[1, 2]"),
    ('"x" ', "x"),
])
def test_http_error_bodies(body, expected):
    c = client_for(lambda req: httpx.Response(
        500, text=body, headers={"content-type": "application/json"}))
    with pytest.raises(ServerError, match="HTTP 500: " + expected.replace("[", r"\[")):
        list(c.stream_chat([]))
