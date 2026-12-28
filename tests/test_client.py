import asyncio
import socket

import pytest
from fake_server import Reply, say
from pydantic import ValidationError

from proofmark import client
from proofmark.client import ChatClient, ClientError
from proofmark.graders import ToolCall
from proofmark.specs import Endpoint

HELLO = [{"role": "user", "content": "hi"}]


def ask(base_url, *, api_key_env=None, timeout_s=5, **kwargs):
    async def go():
        endpoint = Endpoint(base_url=base_url, model="m", api_key_env=api_key_env)
        async with ChatClient(endpoint) as chat:
            return await chat.chat(
                HELLO, temperature=0.7, seed=42, timeout_s=timeout_s, **kwargs
            )

    return asyncio.run(go())


@pytest.fixture
def fast_retries(monkeypatch):
    monkeypatch.setattr(client, "_RETRY_DELAYS_S", (0, 0))


def test_plain_answer(llm):
    llm.replies = [say("hello")]
    answer = ask(llm.base_url)
    assert (answer.text, answer.tool_calls) == ("hello", [])
    assert (answer.prompt_tokens, answer.completion_tokens) == (11, 7)
    assert answer.finish_reason == "stop"
    assert answer.latency_ms > 0
    assert llm.requests == [
        {
            "model": "m",
            "messages": HELLO,
            "temperature": 0.7,
            "seed": 42,
            "stream": False,
        }
    ]
    assert "authorization" not in llm.headers[0]


def test_tools_are_sent_and_calls_parsed(llm):
    tools = [{"type": "function", "function": {"name": "t"}}]
    llm.replies = [
        say(None, ("t", {"x": 1}), ("t", "{broken"), ("t", ""), ("t", "[1]"))
    ]
    answer = ask(llm.base_url, tools=tools)
    assert llm.requests[0]["tools"] == tools
    assert answer.text == ""
    assert answer.tool_calls == [
        ToolCall("t", {"x": 1}, "id_0"),
        ToolCall("t", None, "id_1"),
        ToolCall("t", {}, "id_2"),
        ToolCall("t", None, "id_3"),
    ]


def test_missing_id_and_dict_arguments_are_normalised(llm):
    call = {"function": {"name": "t", "arguments": {"x": 1}}}
    llm.replies = [Reply({"choices": [{"message": {"tool_calls": [call]}}]})]
    answer = ask(llm.base_url)
    assert answer.tool_calls == [ToolCall("t", {"x": 1}, "call_0")]
    assert answer.prompt_tokens is None
    assert answer.message["tool_calls"] == [
        {
            "id": "call_0",
            "type": "function",
            "function": {"name": "t", "arguments": '{"x": 1}'},
        }
    ]


def test_retries_while_the_model_loads(llm, fast_retries):
    llm.replies = [Reply("loading", 503), Reply("busy", 429), say("ready")]
    assert ask(llm.base_url).text == "ready"
    assert len(llm.requests) == 3


def test_retries_run_out(llm, fast_retries):
    llm.replies = [Reply("loading", 503)] * 5
    with pytest.raises(ClientError, match="HTTP 503: loading"):
        ask(llm.base_url)
    assert len(llm.requests) == 3


def test_other_http_errors_are_not_retried(llm):
    llm.replies = [Reply("no such model", 404)]
    with pytest.raises(ClientError, match="HTTP 404: no such model"):
        ask(llm.base_url)
    assert len(llm.requests) == 1


def test_timeout(llm):
    llm.replies = [say("late", delay_s=0.3)]
    with pytest.raises(ClientError, match=r"no answer within 0\.05 s"):
        ask(llm.base_url, timeout_s=0.05)


def test_server_down():
    with socket.socket() as sock:  # bound but not listening
        sock.bind(("127.0.0.1", 0))
        with pytest.raises(ClientError, match="is the server running"):
            ask(f"http://127.0.0.1:{sock.getsockname()[1]}/v1")


@pytest.mark.parametrize(
    "body",
    [
        "<html>",
        "[]",
        {"choices": []},
        {"error": "x"},
        {"choices": [{"message": {"content": [1]}}]},
        {"choices": [{"message": {"tool_calls": [{}]}}]},
    ],
)
def test_malformed_responses(llm, body):
    llm.replies = [Reply(body)]
    with pytest.raises(ClientError, match="unexpected response shape"):
        ask(llm.base_url)


def test_api_key_is_sent_and_redacted_from_errors(llm, monkeypatch):
    monkeypatch.setenv("TEST_KEY", "sk-secret\n")
    llm.replies = [Reply("bad key sk-secret", 401)]
    with pytest.raises(ClientError) as caught:
        ask(llm.base_url, api_key_env="TEST_KEY")
    assert llm.headers[0]["authorization"] == "Bearer sk-secret"
    assert "sk-secret" not in str(caught.value)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("TEST_KEY", raising=False)
    with pytest.raises(ClientError, match="TEST_KEY is not set"):
        ask("http://localhost/v1", api_key_env="TEST_KEY")


def test_local_calls_ignore_system_proxy(llm, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    llm.replies = [say("direct")]
    assert ask(llm.base_url).text == "direct"


@pytest.mark.parametrize(
    "url",
    [
        "localhost:8080/v1",
        "ftp://x/v1",
        "http://",
        "http://user:pw@host/v1",
        "http://host/v1?key=abc",
    ],
)
def test_bad_base_urls(url):
    with pytest.raises(ValidationError):
        Endpoint(base_url=url, model="m")


def test_base_url_trailing_slash_is_dropped():
    assert Endpoint(base_url="http://h/v1/", model="m").base_url == "http://h/v1"
