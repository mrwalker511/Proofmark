"""Async client for OpenAI-compatible chat servers."""

import asyncio
import ipaddress
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import urlsplit

import httpx

from proofmark.graders import ToolCall
from proofmark.specs import Endpoint

# llama.cpp answers 503 while a model loads; cloud servers use 429 for rate limits.
_RETRY_STATUSES = {429, 503}
_RETRY_DELAYS_S = (1.0, 2.0, 4.0)


class ClientError(Exception):
    """The server could not give a usable answer. Not the model's fault."""


class FatalClientError(ClientError):
    """Every further request would fail the same way, so stop the run."""


@dataclass(frozen=True)
class ChatResponse:
    text: str
    tool_calls: list[ToolCall]
    message: dict[str, Any]  # append to `messages` to continue the conversation
    latency_ms: float  # the successful attempt only, without retry waits
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None


class ChatClient:
    def __init__(self, endpoint: Endpoint) -> None:
        self._endpoint = endpoint
        self._key = _read_key(endpoint.api_key_env)
        self._http = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {self._key}"} if self._key else {},
            # chat() enforces the overall limit; only connecting has its own.
            timeout=httpx.Timeout(None, connect=10),
            # Never route a local model through a system-wide proxy.
            trust_env=not _is_loopback(endpoint.base_url),
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._http.aclose()

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float,
        seed: int,
        timeout_s: float,
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatResponse:
        body = {
            "model": self._endpoint.model,
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "stream": False,
        }
        if tools:
            body["tools"] = tools
        try:
            async with asyncio.timeout(timeout_s):
                response, latency_ms = await self._post(body)
        except TimeoutError:
            raise ClientError(f"no answer within {timeout_s:g} s") from None
        except httpx.ConnectError as exc:
            raise FatalClientError(
                f"cannot connect to {self._endpoint.base_url}; is the server running?"
            ) from exc
        except httpx.HTTPError as exc:
            raise ClientError(self._redact(f"{type(exc).__name__}: {exc}")) from exc
        if not response.is_success:
            # 401: bad key. 404: wrong URL or model name.
            fatal = response.status_code in (401, 404)
            raise (FatalClientError if fatal else ClientError)(
                self._redact(f"HTTP {response.status_code}: {response.text}")[:500]
            )
        return _parse(response, latency_ms)

    async def _post(self, body: dict[str, Any]) -> tuple[httpx.Response, float]:
        url = f"{self._endpoint.base_url}/chat/completions"
        for delay in (*_RETRY_DELAYS_S, None):
            started = time.perf_counter()
            response = await self._http.post(url, json=body)
            latency_ms = (time.perf_counter() - started) * 1000
            if response.status_code not in _RETRY_STATUSES or delay is None:
                break
            await asyncio.sleep(delay)
        return response, latency_ms

    def _redact(self, text: str) -> str:
        """Errors are saved to the database, and some servers echo the key."""
        return text.replace(self._key, "[redacted]") if self._key else text


def _read_key(env_name: str | None) -> str | None:
    if env_name is None:
        return None
    key = os.environ.get(env_name, "").strip()
    if not key:
        raise ClientError(f"environment variable {env_name} is not set")
    return key


def _is_loopback(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _parse(response: httpx.Response, latency_ms: float) -> ChatResponse:
    try:
        data = response.json()
        choice = data["choices"][0]
        raw = choice["message"]
        text = raw.get("content") or ""
        if not isinstance(text, str):
            raise TypeError("message content is not text")
        calls, raw_calls = [], []
        for index, item in enumerate(raw.get("tool_calls") or []):
            name = item["function"]["name"]
            arguments = item["function"].get("arguments")
            # Some local servers leave out the id, but tool results need one.
            call_id = item.get("id") or f"call_{index}"
            calls.append(ToolCall(name, _parse_arguments(arguments), call_id))
            raw_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments
                        if isinstance(arguments, str)
                        else json.dumps(arguments or {}),
                    },
                }
            )
        usage = data.get("usage") or {}
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if raw_calls:
            message["tool_calls"] = raw_calls
        return ChatResponse(
            text=text,
            tool_calls=calls,
            message=message,
            latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
        )
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ClientError(
            f"unexpected response shape ({type(exc).__name__}: {exc})"
        ) from exc


def _parse_arguments(arguments: Any) -> dict[str, Any] | None:
    """Tool arguments as a dict, or None if the model sent something unusable."""
    if arguments is None or arguments == "":
        return {}  # how several servers report a call without arguments
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            return None
    return arguments if isinstance(arguments, dict) else None
