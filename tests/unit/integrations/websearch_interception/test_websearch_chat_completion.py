"""
Integration tests for WebSearch interception with chat completions API.

Tests the end-to-end flow of websearch_interception callback with
litellm.acompletion() for transparent server-side web search execution.
"""

import asyncio
import itertools
import json
from collections.abc import AsyncIterator, Mapping
from datetime import datetime, timezone
from typing import Final, Literal
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat import ChatCompletionChunk
from pydantic import ValidationError

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.websearch_interception.handler import (
    WebSearchInterceptionLogger,
)
from litellm.integrations.websearch_interception.tools import get_litellm_web_search_tool_openai
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.guardrails.guardrail_hooks.tool_permission import ToolPermissionGuardrail
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.integrations.websearch_interception import RichWebSearchInput
from litellm.types.utils import CallTypes, LlmProviders, ModelResponse

from .conftest import FINAL_ANSWER, offered_tool_names, request_bodies


def _chat_sse(delta: dict[str, object], finish_reason: str | None = None, wire_id: str = "chatcmpl-fixture") -> bytes:
    payload: Final = {
        "id": wire_id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


def _usage_sse(
    prompt_tokens: int, completion_tokens: int, wire_id: str = "chatcmpl-fixture", cost: float | None = None
) -> bytes:
    payload: Final = {
        "id": wire_id,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "test-model",
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            **({"cost": cost} if cost is not None else {}),
        },
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


class _GatedSSEStream(httpx.AsyncByteStream):
    def __init__(self, first: bytes, rest: bytes, release: asyncio.Event) -> None:
        self.first = first
        self.rest = rest
        self.release = release
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.first
        await self.release.wait()
        yield self.rest

    async def aclose(self) -> None:
        self.closed.set()


class _RecordingWebSearchLogger(WebSearchInterceptionLogger):
    def __init__(self, failure: bool = False, max_agentic_loops: int | None = None) -> None:
        super().__init__(enabled_providers=[LlmProviders.HOSTED_VLLM], max_agentic_loops=max_agentic_loops)
        self.queries: asyncio.Queue[str] = asyncio.Queue()
        self.failure = failure

    async def _execute_search(
        self,
        query: str,
        kwargs: Mapping[str, object] | None = None,
        rich: RichWebSearchInput | None = None,
    ) -> tuple[str, SearchResponse | None]:
        self.queries.put_nowait(query)
        if self.failure:
            raise RuntimeError("fixture unavailable")
        return "fixture result", None


class _RoundObserver(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rounds: asyncio.Queue[tuple[str, int, object, object, object]] = asyncio.Queue()
        self.costs: asyncio.Queue[float | None] = asyncio.Queue()

    async def async_log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        if isinstance(response_obj, ModelResponse) and response_obj.usage is not None:
            litellm_params: Final = kwargs.get("litellm_params")
            cost: Final = kwargs.get("response_cost")
            self.costs.put_nowait(float(cost) if isinstance(cost, (float, int)) else None)
            self.rounds.put_nowait(
                (
                    response_obj.id,
                    response_obj.usage.total_tokens,
                    litellm_params.get("metadata") if isinstance(litellm_params, Mapping) else None,
                    litellm_params.get("litellm_metadata") if isinstance(litellm_params, Mapping) else None,
                    kwargs.get("user"),
                )
            )


@pytest.mark.asyncio
async def test_declared_web_search_stream_yields_text_before_backend_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release: Final = asyncio.Event()
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_GatedSSEStream(
                _chat_sse({"content": "Hello"}),
                _chat_sse({"content": " world"}) + _chat_sse({}, "stop") + _usage_sse(3, 2) + b"data: [DONE]\n\n",
                release,
            ),
        )

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=[{"role": "user", "content": "Say hello"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=[{"type": "function", "function": {"name": "litellm_web_search"}}],
            stream=True,
            stream_options={"include_usage": True},
            client=handler,
        )
        try:
            first: Final = await asyncio.wait_for(anext(stream), timeout=2)
            assert first.choices[0].delta.content == "Hello"
            assert not release.is_set()
        finally:
            release.set()
        remaining: Final = [chunk async for chunk in stream]
    finally:
        release.set()
        await handler.client.aclose()

    request: Final = await asyncio.wait_for(requests.get(), timeout=2)
    assert request["stream"] is True
    assert requests.empty()
    assert logger.queries.empty()
    choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in (first, *remaining)))
    assert "".join(choice.delta.content or "" for choice in choices) == "Hello world"
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["stop"]


@pytest.mark.asyncio
async def test_declared_web_search_stream_preserves_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                _chat_sse({"refusal": "Cannot "})
                + _chat_sse({"refusal": "help with that"})
                + _chat_sse({}, "stop")
                + _usage_sse(3, 2)
                + b"data: [DONE]\n\n"
            ),
        )

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=[{"role": "user", "content": "Respond to this request"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=[{"type": "function", "function": {"name": "litellm_web_search"}}],
            stream=True,
            client=handler,
        )
        chunks: Final = [chunk async for chunk in stream]
    finally:
        await handler.client.aclose()

    state: Final = ChatCompletionStreamState()
    for chunk in chunks:
        state.handle_chunk(ChatCompletionChunk.model_validate(chunk.model_dump(exclude_none=True)))
    message: Final = state.get_final_completion().choices[0].message
    choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))
    assert message.refusal == "Cannot help with that"
    assert message.content in (None, "")
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["stop"]
    assert all(getattr(chunk, "usage", None) is None for chunk in chunks)
    assert requests.qsize() == 1
    assert logger.queries.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected_result"),
    ((False, "fixture result"), (True, "Search failed: fixture unavailable")),
)
@pytest.mark.parametrize("history_kind", ("text", "content_parts", "tool_calls"))
async def test_split_web_search_stream_executes_search_and_streams_followup(
    monkeypatch: pytest.MonkeyPatch,
    failure: bool,
    expected_result: str,
    history_kind: str,
) -> None:
    call_number: Final = itertools.count()
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger(failure=failure)
    monkeypatch.setattr(litellm, "callbacks", [logger])
    first_body: Final = (
        _chat_sse(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_fixture",
                        "type": "function",
                        "function": {"name": "litellm_web_search", "arguments": '{"query":"fixture'},
                    }
                ]
            }
        )
        + _chat_sse({"tool_calls": [{"index": 0, "function": {"arguments": ' query"}'}}]})
        + _chat_sse({}, "tool_calls")
        + _usage_sse(2, 3)
        + b"data: [DONE]\n\n"
    )
    second_body: Final = (
        _chat_sse({"content": "The answer"}) + _chat_sse({}, "stop") + _usage_sse(4, 5) + b"data: [DONE]\n\n"
    )

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        body: Final = first_body if next(call_number) == 0 else second_body
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    history: Final = (
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_prior",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_prior", "content": "Prior result"},
        ]
        if history_kind == "tool_calls"
        else []
    )
    messages: Final = [
        *history,
        {
            "role": "user",
            "content": (
                [{"type": "text", "text": "Find fixture"}, {"type": "text", "text": " query"}]
                if history_kind == "content_parts"
                else "Find fixture query"
            ),
        },
    ]
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=messages,
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=[{"type": "function", "function": {"name": "litellm_web_search"}}],
            stream=True,
            stream_options={"include_usage": True},
            client=handler,
        )
        chunks: Final = [chunk async for chunk in stream]
    finally:
        await handler.client.aclose()

    first_request: Final = await asyncio.wait_for(requests.get(), timeout=2)
    second_request: Final = await asyncio.wait_for(requests.get(), timeout=2)
    assert requests.empty()
    assert first_request["stream"] is True
    assert second_request["stream"] is True
    assert second_request["messages"][:-2] == first_request["messages"]
    assert second_request["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call_fixture",
        "content": expected_result,
    }
    assert await asyncio.wait_for(logger.queries.get(), timeout=2) == "fixture query"
    assert logger.queries.empty()
    choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))
    assert "".join(choice.delta.content or "" for choice in choices) == "The answer"
    assert all(not choice.delta.tool_calls for choice in choices)
    search_markers: Final = tuple(
        field["web_search_calls"]
        for choice in choices
        if (field := choice.delta.provider_specific_fields) and "web_search_calls" in field
    )
    assert len(search_markers) == 1
    assert search_markers[0][0]["action"]["query"] == "fixture query"
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["stop"]
    usage: Final = [value for chunk in chunks if (value := getattr(chunk, "usage", None)) is not None]
    assert len(usage) == 1
    assert (usage[0].prompt_tokens, usage[0].completion_tokens, usage[0].total_tokens) == (6, 8, 14)


@pytest.mark.asyncio
async def test_web_search_stream_close_closes_upstream_without_search(monkeypatch: pytest.MonkeyPatch) -> None:
    release: Final = asyncio.Event()
    raw_stream: Final = _GatedSSEStream(
        _chat_sse({"content": "partial"}),
        _chat_sse({}, "stop") + b"data: [DONE]\n\n",
        release,
    )
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=raw_stream)

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=[{"role": "user", "content": "Stop after partial"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=[{"type": "function", "function": {"name": "litellm_web_search"}}],
            stream=True,
            client=handler,
        )
        first: Final = await asyncio.wait_for(anext(stream), timeout=2)
        assert first.choices[0].delta.content == "partial"
        await asyncio.wait_for(stream.aclose(), timeout=2)
    finally:
        release.set()
        await handler.client.aclose()

    assert raw_stream.closed.is_set()
    assert requests.qsize() == 1
    assert logger.queries.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize(("after_search", "logging_disabled"), ((False, False), (True, False), (False, True)))
async def test_web_search_disconnect_bills_only_the_consumed_rounds_once(
    monkeypatch: pytest.MonkeyPatch, after_search: bool, logging_disabled: bool
) -> None:
    release: Final = asyncio.Event()
    partial: Final = _GatedSSEStream(
        _usage_sse(4, 5, wire_id="wire_partial", cost=0.005)
        + _chat_sse({"content": "partial answer"}, wire_id="wire_partial"),
        _chat_sse({}, "stop", wire_id="wire_partial") + b"data: [DONE]\n\n",
        release,
    )
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger()
    observer: Final = _RoundObserver()
    monkeypatch.setattr(litellm, "callbacks", [logger, observer])

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        if after_search and requests.qsize() == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    _chat_sse(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_search",
                                    "type": "function",
                                    "function": {
                                        "name": "litellm_web_search",
                                        "arguments": '{"query":"fixture query"}',
                                    },
                                }
                            ]
                        },
                        wire_id="wire_search",
                    )
                    + _chat_sse({}, "tool_calls", wire_id="wire_search")
                    + _usage_sse(2, 3, wire_id="wire_search", cost=0.002)
                    + b"data: [DONE]\n\n"
                ),
            )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=partial)

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=[{"role": "user", "content": "Find fixture query"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=[{"type": "function", "function": {"name": "litellm_web_search"}}],
            stream=True,
            client=handler,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content == "partial answer":
                break
        assert not release.is_set()
        monkeypatch.setattr(litellm, "disable_streaming_logging", logging_disabled)
        for _ in range(2):
            await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
                request=None,
                request_data={"litellm_logging_obj": stream.logging_obj},
                response=stream,
                client_disconnected=True,
            )
        observed: Final = tuple(
            [
                await asyncio.wait_for(observer.rounds.get(), timeout=3)
                for _ in range(0 if logging_disabled else 1 + int(after_search))
            ]
        )
    finally:
        release.set()
        await handler.client.aclose()

    assert [(round_id, tokens) for round_id, tokens, *_ in observed] == (
        [] if logging_disabled else [*([("wire_search", 5)] if after_search else []), ("wire_partial", 9)]
    )
    assert tuple(observer.costs.get_nowait() for _ in observed) == pytest.approx(
        () if logging_disabled else (*((0.002,) if after_search else ()), 0.005)
    )
    assert observer.rounds.empty()
    assert observer.costs.empty()
    assert requests.qsize() == 1 + int(after_search)
    assert partial.closed.is_set()


@pytest.mark.asyncio
async def test_incomplete_web_search_arguments_are_not_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    body: Final = (
        _chat_sse(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_fixture",
                        "type": "function",
                        "function": {"name": "litellm_web_search", "arguments": '{"query":"unfinished'},
                    }
                ]
            }
        )
        + _chat_sse({}, "length")
        + b"data: [DONE]\n\n"
    )

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=[{"role": "user", "content": "Find something"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=[{"type": "function", "function": {"name": "litellm_web_search"}}],
            stream=True,
            client=handler,
        )
        chunks: Final = [chunk async for chunk in stream]
    finally:
        await handler.client.aclose()

    choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["length"]
    assert logger.queries.empty()
    assert requests.qsize() == 1


@pytest.mark.asyncio
async def test_malformed_web_search_arguments_fail_without_search(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    body: Final = (
        _chat_sse(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_fixture",
                        "type": "function",
                        "function": {"name": "litellm_web_search", "arguments": '{"query":'},
                    }
                ]
            }
        )
        + _chat_sse({}, "tool_calls")
        + b"data: [DONE]\n\n"
    )

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=[{"role": "user", "content": "Find something"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=[{"type": "function", "function": {"name": "litellm_web_search"}}],
            stream=True,
            client=handler,
        )
        with pytest.raises(ValidationError):
            _ = [chunk async for chunk in stream]
    finally:
        await handler.client.aclose()

    assert logger.queries.empty()
    assert requests.qsize() == 1


@pytest.mark.asyncio
async def test_mixed_web_search_and_client_tool_stream_keeps_client_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    body: Final = (
        _chat_sse(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_search",
                        "type": "function",
                        "function": {"name": "litellm_web_search", "arguments": '{"query":"fixture query"}'},
                    },
                    {
                        "index": 1,
                        "id": "call_client",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    },
                ]
            }
        )
        + _chat_sse({}, "tool_calls")
        + b"data: [DONE]\n\n"
    )

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=[{"role": "user", "content": "Search and check weather"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=[
                {"type": "function", "function": {"name": "litellm_web_search"}},
                {"type": "function", "function": {"name": "get_weather"}},
            ],
            stream=True,
            client=handler,
        )
        chunks: Final = [chunk async for chunk in stream]
    finally:
        await handler.client.aclose()

    choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))
    visible_calls: Final = tuple(itertools.chain.from_iterable(choice.delta.tool_calls or () for choice in choices))
    assert [(call.id, call.function.name) for call in visible_calls] == [("call_client", "get_weather")]
    sdk_state: Final = ChatCompletionStreamState()
    for chunk in chunks:
        sdk_state.handle_chunk(ChatCompletionChunk.model_validate(chunk.model_dump(exclude_none=True)))
    sdk_calls: Final = sdk_state.get_final_completion().choices[0].message.tool_calls
    assert sdk_calls is not None
    assert [(call.id, call.function.name, call.function.arguments) for call in sdk_calls] == [
        ("call_client", "get_weather", "{}")
    ]
    search_markers: Final = tuple(
        field["web_search_calls"]
        for choice in choices
        if (field := choice.delta.provider_specific_fields) and "web_search_calls" in field
    )
    assert len(search_markers) == 1
    assert search_markers[0][0]["status"] == "completed"
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["tool_calls"]
    assert await asyncio.wait_for(logger.queries.get(), timeout=2) == "fixture query"
    assert logger.queries.empty()
    assert requests.qsize() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("include_usage", (None, False, True))
@pytest.mark.parametrize(
    ("margin", "expected_costs"),
    ((0.5, (0.003, 0.0075)), ({"fixed_amount": 0.001}, (0.003, 0.006))),
)
async def test_web_search_stream_logs_each_backend_round_with_own_usage_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
    include_usage: bool | None,
    margin: float | dict[str, float],
    expected_costs: tuple[float, float],
) -> None:
    call_number: Final = itertools.count()
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger()
    observer: Final = _RoundObserver()
    monkeypatch.setattr(litellm, "callbacks", [logger, observer])
    monkeypatch.setattr(litellm, "cost_margin_config", {"hosted_vllm": margin})

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        first: Final = next(call_number) == 0
        wire_id: Final = "wire_search" if first else "wire_answer"
        body: Final = (
            (
                _chat_sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_search",
                                "type": "function",
                                "function": {"name": "litellm_web_search", "arguments": '{"query":"fixture query"}'},
                            }
                        ]
                    },
                    wire_id=wire_id,
                )
                + _chat_sse({}, "tool_calls", wire_id=wire_id)
                if first
                else _chat_sse({"content": "answer"}, wire_id=wire_id) + _chat_sse({}, "stop", wire_id=wire_id)
            )
            + _usage_sse(2, 3, wire_id=wire_id, cost=0.002 if first else 0.005)
            + b"data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=[{"role": "user", "content": "Find fixture query"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=[{"type": "function", "function": {"name": "litellm_web_search"}}],
            stream=True,
            user="user_fixture",
            metadata={"session_id": "session_fixture"},
            client=handler,
            **({"stream_options": {"include_usage": include_usage}} if include_usage is not None else {}),
        )
        chunks: Final = [chunk async for chunk in stream]
        observed: Final = (
            await asyncio.wait_for(observer.rounds.get(), timeout=3),
            await asyncio.wait_for(observer.rounds.get(), timeout=3),
        )
    finally:
        await handler.client.aclose()

    assert [(round_id, tokens) for round_id, tokens, *_ in observed] == [
        ("wire_search", 5),
        ("wire_answer", 5),
    ]
    assert observer.rounds.empty()
    assert (observer.costs.get_nowait(), observer.costs.get_nowait()) == pytest.approx(expected_costs)
    assert observer.costs.empty()
    assert all(
        (isinstance(metadata, Mapping) and metadata.get("session_id") == "session_fixture")
        or (isinstance(litellm_metadata, Mapping) and litellm_metadata.get("session_id") == "session_fixture")
        for _, _, metadata, litellm_metadata, _ in observed
    )
    assert all(user == "user_fixture" for _, _, _, _, user in observed)
    sent: Final = (requests.get_nowait(), requests.get_nowait())
    assert requests.empty()
    assert all(request["stream_options"] == {"include_usage": True} for request in sent)
    assert sent[1]["messages"][-1]["content"] == "fixture result"
    usages: Final = tuple(value for chunk in chunks if (value := getattr(chunk, "usage", None)) is not None)
    assert len(usages) == int(include_usage is True)
    if include_usage is True:
        assert (usages[0].prompt_tokens, usages[0].completion_tokens, usages[0].total_tokens) == (4, 6, 10)
        assert usages[0].cost == pytest.approx(sum(expected_costs))
        rebuilt: Final = litellm.stream_chunk_builder(chunks, logging_obj=stream.logging_obj)
        assert isinstance(rebuilt, ModelResponse)
        assert stream.logging_obj.response_cost_calculator(rebuilt) == pytest.approx(sum(expected_costs))


@pytest.mark.asyncio
@pytest.mark.parametrize(("keep_client_tool", "override_tool_params"), ((False, False), (True, False), (True, True)))
async def test_web_search_stream_stops_if_final_reply_still_asks_to_search(
    monkeypatch: pytest.MonkeyPatch, keep_client_tool: bool, override_tool_params: bool
) -> None:
    call_number: Final = itertools.count()
    requests: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()
    logger: Final = _RecordingWebSearchLogger(max_agentic_loops=1)
    monkeypatch.setattr(litellm, "callbacks", [logger])
    client_tools: Final = [{"type": "function", "function": {"name": "get_weather"}}] if keep_client_tool else []
    tools: Final = [get_litellm_web_search_tool_openai(), *client_tools]
    extra_body: Final = {
        "chat_template_kwargs": {"fixture": True},
        **({"tools": tools, "tool_choice": "required"} if override_tool_params else {}),
    }

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(json.loads(request.content))
        index: Final = next(call_number)
        assert index < 3
        body: Final = (
            _chat_sse(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"call_{index}",
                            "type": "function",
                            "function": {
                                "name": "litellm_web_search",
                                "arguments": '{"query":"fixture query"}',
                            },
                        }
                    ]
                }
            )
            + _chat_sse({}, "tool_calls")
            + b"data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/test-model",
            messages=[{"role": "user", "content": "Keep searching"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            tools=tools,
            tool_choice={"type": "required"},
            extra_body=extra_body,
            stream=True,
            client=handler,
        )
        chunks: Final = [chunk async for chunk in stream]
    finally:
        await handler.client.aclose()

    sent: Final = tuple(requests.get_nowait() for _ in range(requests.qsize()))
    assert len(sent) == 3
    assert offered_tool_names(sent[-1]) == (["get_weather"] if keep_client_tool else [])
    assert sent[-1]["chat_template_kwargs"] == {"fixture": True}
    if keep_client_tool:
        assert sent[-1]["tool_choice"] == "auto"
    assert logger.queries.get_nowait() == "fixture query"
    assert logger.queries.empty()
    choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))
    assert all(not choice.delta.tool_calls for choice in choices)
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["stop"]


@pytest.fixture
def mock_search_response():
    """Mock search response from litellm.asearch()"""
    mock_response = MagicMock()
    mock_response.results = [
        MagicMock(
            title="Weather in San Francisco",
            url="https://weather.com/sf",
            snippet="Current weather: 65°F, partly cloudy",
        )
    ]
    return mock_response


@pytest.fixture
def websearch_logger():
    """Create a WebSearchInterceptionLogger instance"""
    return WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI, LlmProviders.MINIMAX])


@pytest.mark.asyncio
async def test_websearch_chat_completion_hook_detection():
    """Test that websearch hook correctly detects tool calls in response."""
    from litellm.types.utils import (
        ChatCompletionMessageToolCall,
        Choices,
        Function,
        Message,
    )

    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    # Mock response with litellm_web_search tool call
    mock_response = ModelResponse(
        id="test-123",
        choices=[
            Choices(
                finish_reason="tool_calls",
                index=0,
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="call_123",
                            type="function",
                            function=Function(
                                name="litellm_web_search",
                                arguments='{"query": "weather in SF"}',
                            ),
                        )
                    ],
                ),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    # Test should_run_chat_completion_agentic_loop
    should_run, tools_dict = await websearch_logger.async_should_run_chat_completion_agentic_loop(
        response=mock_response,
        model="gpt-4o",
        messages=[{"role": "user", "content": "What's the weather?"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "litellm_web_search"},
            }
        ],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    # Verify hook detected the tool call
    assert should_run is True
    assert "tool_calls" in tools_dict
    assert len(tools_dict["tool_calls"]) == 1
    assert tools_dict["tool_calls"][0]["name"] == "litellm_web_search"
    assert tools_dict["response_format"] == "openai"


@pytest.mark.asyncio
async def test_websearch_not_triggered_without_tool():
    """Test that websearch hook is NOT triggered when no web search tool in request."""
    from litellm.types.utils import Choices, Message

    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    mock_response = ModelResponse(
        id="test-123",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    role="assistant",
                    content="Here's the answer",
                    tool_calls=None,
                ),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    # Test without web search tool
    should_run, tools_dict = await websearch_logger.async_should_run_chat_completion_agentic_loop(
        response=mock_response,
        model="gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "some_other_tool"},
            }
        ],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    # Verify hook did NOT trigger
    assert should_run is False
    assert tools_dict == {}


@pytest.mark.asyncio
async def test_websearch_not_triggered_for_disabled_provider():
    """Test that websearch hook is NOT triggered for providers not in enabled_providers."""
    from litellm.types.utils import (
        ChatCompletionMessageToolCall,
        Choices,
        Function,
        Message,
    )

    # Only enable bedrock
    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.BEDROCK])

    mock_response = ModelResponse(
        id="test-123",
        choices=[
            Choices(
                finish_reason="tool_calls",
                index=0,
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="call_123",
                            type="function",
                            function=Function(
                                name="litellm_web_search",
                                arguments='{"query": "test"}',
                            ),
                        )
                    ],
                ),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    # Test with OpenAI provider (not enabled)
    should_run, tools_dict = await websearch_logger.async_should_run_chat_completion_agentic_loop(
        response=mock_response,
        model="gpt-4o",
        messages=[{"role": "user", "content": "test"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "litellm_web_search"},
            }
        ],
        stream=False,
        custom_llm_provider="openai",  # Not in enabled_providers
        kwargs={},
    )

    # Verify hook did NOT trigger
    assert should_run is False
    assert tools_dict == {}


@pytest.mark.asyncio
async def test_websearch_json_serialization_fix():
    """Test that tool call arguments are properly JSON serialized.

    Regression test for the bug where arguments were converted to Python
    string representation instead of proper JSON, causing providers like
    MiniMax to reject requests with 'invalid function arguments json string'.
    """
    from litellm.integrations.websearch_interception.transformation import (
        WebSearchTransformation,
    )

    # Mock tool calls with dict input
    tool_calls = [
        {
            "id": "call_123",
            "name": "litellm_web_search",
            "input": {"query": "weather in SF"},  # Dict input
        }
    ]

    search_results = ["Weather: 65°F, partly cloudy"]

    # Transform to OpenAI format
    assistant_message, tool_messages = WebSearchTransformation.transform_response(
        tool_calls=tool_calls,
        search_results=search_results,
        response_format="openai",
    )

    # Verify arguments are properly JSON serialized
    import json

    arguments_str = assistant_message["tool_calls"][0]["function"]["arguments"]

    # Should be valid JSON
    parsed_args = json.loads(arguments_str)
    assert parsed_args == {"query": "weather in SF"}

    # Should NOT be Python string representation like "{'query': 'weather in SF'}"
    assert arguments_str == '{"query": "weather in SF"}'
    assert arguments_str != "{'query': 'weather in SF'}"


@pytest.mark.asyncio
async def test_maybe_run_chat_completion_agentic_loop_calls_chat_completion_hook():
    """Regression test: maybe_run_chat_completion_agentic_loop must call
    async_should_run_chat_completion_agentic_loop, not async_should_run_agentic_loop.

    Before the fix, the function used the wrong gate check and wrong hook,
    causing WebSearchInterceptionLogger to never intercept chat completion requests
    even when the LLM returned a litellm_web_search tool call.
    """
    from litellm.litellm_core_utils.chat_completion_agentic_loop import (
        maybe_run_chat_completion_agentic_loop,
    )
    from litellm.types.utils import (
        ChatCompletionMessageToolCall,
        Choices,
        Function,
        Message,
    )

    mock_response = ModelResponse(
        id="test-regression-123",
        choices=[
            Choices(
                finish_reason="tool_calls",
                index=0,
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="call_abc",
                            type="function",
                            function=Function(
                                name="litellm_web_search",
                                arguments='{"query": "latest news"}',
                            ),
                        )
                    ],
                ),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    sentinel = ModelResponse(
        id="sentinel-final",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(role="assistant", content="Here is the news."),
            )
        ],
        model="gpt-4o",
        object="chat.completion",
        created=1234567890,
    )

    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    chat_completion_hook_called = False

    async def fake_should_run_chat_completion(response, model, messages, tools, stream, custom_llm_provider, kwargs):
        nonlocal chat_completion_hook_called
        chat_completion_hook_called = True
        return True, {
            "tool_calls": [{"id": "call_abc", "name": "litellm_web_search", "input": {"query": "latest news"}}],
            "tool_type": "websearch",
            "provider": "openai",
            "response_format": "openai",
        }

    async def fake_build_plan(tools, model, messages, response, optional_params, logging_obj, stream, kwargs):
        from litellm.types.integrations.custom_logger import AgenticLoopPlan

        return AgenticLoopPlan(run_agentic_loop=False, response_override=sentinel)

    websearch_logger.async_should_run_chat_completion_agentic_loop = fake_should_run_chat_completion
    websearch_logger.async_build_chat_completion_agentic_loop_plan = fake_build_plan

    import litellm as _litellm

    original_callbacks = _litellm.callbacks[:]
    _litellm.callbacks = [websearch_logger]

    mock_logging_obj = MagicMock()
    mock_logging_obj.dynamic_success_callbacks = None

    try:
        result = await maybe_run_chat_completion_agentic_loop(
            response=mock_response,
            model="gpt-4o",
            messages=[{"role": "user", "content": "Latest news?"}],
            optional_params={
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "litellm_web_search"},
                    }
                ]
            },
            kwargs={},
            logging_obj=mock_logging_obj,
            custom_llm_provider="openai",
            stream=False,
        )
    finally:
        _litellm.callbacks = original_callbacks

    assert chat_completion_hook_called, (
        "async_should_run_chat_completion_agentic_loop was never called; "
        "maybe_run_chat_completion_agentic_loop used the wrong hook"
    )
    assert result is sentinel, "Expected agentic loop to return sentinel final response"


@pytest.mark.asyncio
async def test_execute_chat_completion_agentic_loop_strips_tool_choice():
    """Regression: _execute_chat_completion_agentic_loop must not forward tool_choice
    from the original request into the follow-up synthesis call.

    When the original request forces tool_choice to litellm_web_search, merging
    optional_params into the follow-up params without explicit removal causes the
    model to call the search tool again instead of synthesizing an answer.
    """

    websearch_logger = WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])

    captured_kwargs: dict = {}

    async def fake_acompletion(**kwargs):
        captured_kwargs.update(kwargs)
        return ModelResponse(id="followup", model="gpt-4o", object="chat.completion")

    async def fake_search(query):
        return ("Bitcoin price is $60,000", None)

    with patch.object(websearch_logger, "_execute_search", side_effect=fake_search):
        with patch("litellm.acompletion", side_effect=fake_acompletion):
            await websearch_logger._execute_chat_completion_agentic_loop(
                model="gpt-4o",
                messages=[{"role": "user", "content": "What is Bitcoin price?"}],
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "litellm_web_search",
                        "input": {"query": "bitcoin price"},
                    }
                ],
                optional_params={
                    "tools": [{"type": "function", "function": {"name": "litellm_web_search"}}],
                    "tool_choice": {"type": "function", "function": {"name": "litellm_web_search"}},
                    "max_tokens": 512,
                },
                logging_obj=MagicMock(),
                stream=False,
                kwargs={},
            )

    assert "tool_choice" not in captured_kwargs, (
        "tool_choice must not appear in follow-up acompletion kwargs; "
        "it would force the model to call the search tool again instead of synthesizing"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "required"])
async def test_execute_chat_completion_agentic_loop_keeps_an_allowed_tools_choice_without_forcing_another_call(
    mode: str,
    perplexity_search: respx.Route,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    litellm.in_memory_llm_clients_cache.flush_cache()
    followup: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").respond(
        json={
            "id": "followup",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
        }
    )
    tool_choice: Final = {
        "type": "allowed_tools",
        "allowed_tools": {
            "mode": mode,
            "tools": [{"type": "function", "function": {"name": "litellm_web_search"}}],
        },
    }

    await WebSearchInterceptionLogger(enabled_providers=[LlmProviders.OPENAI])._execute_chat_completion_agentic_loop(
        model="gpt-4o",
        messages=[{"role": "user", "content": "What is Bitcoin price?"}],
        tool_calls=[{"id": "call_1", "name": "litellm_web_search", "input": {"query": "bitcoin price"}}],
        optional_params={
            "tools": [
                {"type": "function", "function": {"name": "litellm_web_search"}},
                {"type": "function", "function": {"name": "get_time"}},
            ],
            "tool_choice": tool_choice,
        },
        logging_obj=MagicMock(),
        stream=False,
        kwargs={},
    )

    assert perplexity_search.call_count == 1
    assert json.loads(followup.calls.last.request.content)["tool_choice"] == {
        "type": "allowed_tools",
        "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "litellm_web_search"}}]},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_choice", "followup_tool_choice"),
    [
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [{"type": "function", "function": {"name": "get_time"}}],
                },
            },
            {
                "type": "allowed_tools",
                "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "get_time"}}]},
            },
        ),
        ({"type": "function", "function": {"name": "litellm_web_search"}}, None),
        ("required", None),
    ],
)
async def test_chat_followup_plan_keeps_only_an_allowed_tools_choice(
    tool_choice: object, followup_tool_choice: object, perplexity_search: respx.Route
) -> None:
    plan: Final = await WebSearchInterceptionLogger().async_build_chat_completion_agentic_loop_plan(
        tools={
            "tool_calls": [{"id": "call_abc", "name": "litellm_web_search", "input": {"query": "latest ai news"}}],
            "tool_type": "websearch",
            "provider": "openai",
            "response_format": "openai",
        },
        model="gpt-4o",
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        response=MagicMock(),
        optional_params={"tool_choice": tool_choice, "max_tokens": 512},
        logging_obj=None,
        stream=False,
        kwargs={"custom_llm_provider": "openai"},
    )

    assert plan.request_patch is not None
    assert plan.request_patch.optional_params.get("tool_choice") == followup_tool_choice


if __name__ == "__main__":
    # Run with: pytest test_websearch_chat_completion.py -v -s
    pytest.main([__file__, "-v", "-s"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_model,handler_model,custom_llm_provider",
    [
        ("openrouter/openrouter/free", "openrouter/free", "openrouter"),
        ("bedrock/converse_like/my-endpoint-model", "my-endpoint-model", "bedrock"),
    ],
)
async def test_chat_followup_reuses_the_model_the_caller_requested(
    requested_model: str, handler_model: str, custom_llm_provider: str, perplexity_search: respx.Route
) -> None:
    """The provider handler sees the model after its routing prefixes are stripped, which
    re-qualifying with the provider alone cannot restore."""
    logging_obj: Final = Logging(
        model=requested_model,
        messages=[],
        stream=False,
        call_type=CallTypes.completion.value,
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="call-chat-followup",
        function_id="fn-chat-followup",
    )
    litellm.completion(
        model=requested_model,
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        mock_response="searching",
        litellm_logging_obj=logging_obj,
    )
    logger: Final = WebSearchInterceptionLogger()

    plan: Final = await logger.async_build_chat_completion_agentic_loop_plan(
        tools={
            "tool_calls": [{"id": "call_abc", "name": "litellm_web_search", "input": {"query": "latest ai news"}}],
            "tool_type": "websearch",
            "provider": custom_llm_provider,
            "response_format": "openai",
        },
        model=handler_model,
        messages=[{"role": "user", "content": "What's the latest AI news?"}],
        response=MagicMock(),
        optional_params={},
        logging_obj=logging_obj,
        stream=False,
        kwargs={"custom_llm_provider": custom_llm_provider},
    )

    assert plan.request_patch is not None
    assert plan.request_patch.model == requested_model
    assert perplexity_search.call_count == 1


WEATHER_FUNCTION_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
SEARCH_TOOL_NAME = "litellm_web_search"
NEWS_QUESTION = [{"role": "user", "content": "What's the latest AI news?"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("feature_max_loops", "deployment_max_loops", "searches"),
    [(None, 4, 4), (4, None, 3), (1, None, 3)],
    ids=["deployment cap above the default", "feature cap above the default", "feature cap below the default"],
)
async def test_anthropic_chat_turn_stops_at_the_deployment_cap_with_the_model_answer(
    feature_max_loops: int | None,
    deployment_max_loops: int | None,
    searches: int,
    monkeypatch: pytest.MonkeyPatch,
    anthropic_model: respx.Route,
    perplexity_search: respx.Route,
):
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [WebSearchInterceptionLogger(enabled_providers=["anthropic"], max_agentic_loops=feature_max_loops)],
    )

    response = await litellm.acompletion(
        model="anthropic/claude-sonnet-5-5",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai(), WEATHER_FUNCTION_TOOL],
        max_agentic_loops=deployment_max_loops,
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert not response.choices[0].message.tool_calls
    assert [offered_tool_names(body) for body in request_bodies(anthropic_model)] == [
        *[[SEARCH_TOOL_NAME, "get_weather"]] * (searches + 1),
        ["get_weather"],
    ]
    assert perplexity_search.call_count == searches


@pytest.mark.asyncio
async def test_anthropic_chat_last_follow_up_blocks_tool_calls_when_search_was_the_only_tool(
    monkeypatch, anthropic_model, perplexity_search
):
    """Claude can call a tool it saw earlier in the history even when the request offers none, so the call is blocked."""
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["anthropic"])])

    response = await litellm.acompletion(
        max_agentic_loops=1,
        model="anthropic/claude-sonnet-5-5",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai()],
    )

    last_request = request_bodies(anthropic_model)[-1]
    assert response.choices[0].message.content == FINAL_ANSWER
    assert SEARCH_TOOL_NAME not in offered_tool_names(last_request)
    assert last_request["tool_choice"] == {"type": "none"}


@pytest.mark.asyncio
async def test_openai_chat_turn_at_the_cap_ends_with_the_model_answer(
    monkeypatch, openai_chat_model, perplexity_search
):
    """reasoning_effort none keeps the request on /v1/chat/completions, where the loop runs inside the OpenAI handler."""
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])])

    response = await litellm.acompletion(
        max_agentic_loops=2,
        model="openai/gpt-5.6",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai(), WEATHER_FUNCTION_TOOL],
        reasoning_effort="none",
        api_key="test-openai-key-capped-chat",
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert [offered_tool_names(body) for body in request_bodies(openai_chat_model)] == [
        *[[SEARCH_TOOL_NAME, "get_weather"]] * 3,
        ["get_weather"],
    ]
    assert perplexity_search.call_count == 2


@pytest.mark.asyncio
async def test_openai_chat_bridged_to_responses_at_the_cap_ends_with_the_model_answer(
    monkeypatch, openai_responses_model, perplexity_search
):
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])])

    response = await litellm.acompletion(
        max_agentic_loops=2,
        model="openai/gpt-5.6",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai(), WEATHER_FUNCTION_TOOL],
        api_key="test-openai-key-bridged-chat",
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert [offered_tool_names(body) for body in request_bodies(openai_responses_model)] == [
        *[[SEARCH_TOOL_NAME, "get_weather"]] * 3,
        ["get_weather"],
    ]
    assert perplexity_search.call_count == 2


@pytest.mark.asyncio
async def test_openai_chat_last_follow_up_sends_no_tools_when_search_was_the_only_one(
    monkeypatch, openai_chat_model, perplexity_search
):
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["openai"])])

    response = await litellm.acompletion(
        max_agentic_loops=1,
        model="openai/gpt-5.6",
        messages=NEWS_QUESTION,
        tools=[get_litellm_web_search_tool_openai()],
        tool_choice="required",
        reasoning_effort="none",
        api_key="test-openai-key-search-only-chat",
    )

    last_request = request_bodies(openai_chat_model)[-1]
    assert response.choices[0].message.content == FINAL_ANSWER
    assert "tools" not in last_request
    assert "tool_choice" not in last_request
    assert len(request_bodies(openai_chat_model)) == 3


@pytest.mark.asyncio
async def test_a_search_call_without_a_query_runs_no_search_and_says_so(perplexity_search):
    plan = await WebSearchInterceptionLogger().async_build_chat_completion_agentic_loop_plan(
        tools={
            "tool_calls": [
                {"id": "call_with_query", "name": SEARCH_TOOL_NAME, "input": {"query": "latest ai news"}},
                {"id": "call_without_query", "name": SEARCH_TOOL_NAME, "input": {}},
            ],
            "response_format": "openai",
        },
        model="gpt-5.6",
        messages=NEWS_QUESTION,
        response=MagicMock(),
        optional_params={},
        logging_obj=None,
        stream=False,
        kwargs={"custom_llm_provider": "openai"},
    )

    assert plan.request_patch is not None
    tool_results = {
        message["tool_call_id"]: message["content"]
        for message in plan.request_patch.messages
        if message.get("role") == "tool"
    }
    assert tool_results["call_without_query"] == "No search query provided"
    assert "AI news" in tool_results["call_with_query"]
    assert perplexity_search.call_count == 1


_CONVERSE_CLAUDE: Final = "bedrock/converse/us.anthropic.claude-haiku-4-5-20251001-v1:0"
_INVOKE_CLAUDE: Final = "bedrock/invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0"
_HOSTED_SEARCH: Final = {"type": "web_search"}


def _bedrock_replies(
    content_of_each_turn: tuple[tuple[str, Mapping[str, object]], ...], converse: bool
) -> list[httpx.Response]:
    def reply(stop_reason: str, block: Mapping[str, object]) -> httpx.Response:
        if converse:
            return httpx.Response(
                200,
                json={
                    "output": {"message": {"role": "assistant", "content": [block]}},
                    "stopReason": stop_reason,
                    "usage": {"inputTokens": 5, "outputTokens": 5, "totalTokens": 10},
                    "metrics": {"latencyMs": 1},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "content": [block],
                "stop_reason": stop_reason,
                "usage": {"input_tokens": 5, "output_tokens": 5},
            },
        )

    return [reply(stop_reason, block) for stop_reason, block in content_of_each_turn]


def _claude_on_bedrock(respx_mock: respx.MockRouter, model: str, searches: bool = True) -> respx.Route:
    converse: Final = "/converse/" in model
    search_input: Final = {"name": SEARCH_TOOL_NAME, "input": {"query": "latest ai news"}}
    search: Final = (
        {"toolUse": {"toolUseId": "tool_1", **search_input}}
        if converse
        else {"type": "tool_use", "id": "tool_1", **search_input}
    )
    answer: Final = {"text": FINAL_ANSWER} if converse else {"type": "text", "text": FINAL_ANSWER}
    turns: Final = (("tool_use", search), ("end_turn", answer)) if searches else (("end_turn", answer),)
    return respx_mock.post(url__regex=r"^https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/").mock(
        side_effect=_bedrock_replies(turns, converse)
    )


def _bedrock_tools_and_choice(body: Mapping[str, object]) -> tuple[list[str], object]:
    if "toolConfig" in body:
        config = body["toolConfig"]
        choice = config.get("toolChoice") or {}
        return [tool["toolSpec"]["name"] for tool in config["tools"]], choice.get("tool", {}).get("name")
    return [tool.get("name") for tool in body.get("tools") or []], (body.get("tool_choice") or {}).get("name")


@pytest.fixture
def bedrock_search_interception(monkeypatch: pytest.MonkeyPatch, perplexity_search: respx.Route) -> respx.Route:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "unit-test")
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "callbacks", [WebSearchInterceptionLogger(enabled_providers=["bedrock"])])
    litellm.in_memory_llm_clients_cache.flush_cache()
    return perplexity_search


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [_CONVERSE_CLAUDE, _INVOKE_CLAUDE], ids=["converse", "invoke"])
@pytest.mark.parametrize(
    ("search_ask", "offered", "forced"),
    [
        ({"web_search_options": {}}, [SEARCH_TOOL_NAME], None),
        ({"web_search_options": {}, "tools": [WEATHER_FUNCTION_TOOL]}, ["get_weather", SEARCH_TOOL_NAME], None),
        ({"web_search_options": {}, "tools": [_HOSTED_SEARCH]}, [SEARCH_TOOL_NAME], None),
        ({"web_search_options": {}, "tool_choice": _HOSTED_SEARCH}, [SEARCH_TOOL_NAME], SEARCH_TOOL_NAME),
        ({"tools": [_HOSTED_SEARCH], "tool_choice": _HOSTED_SEARCH}, [SEARCH_TOOL_NAME], SEARCH_TOOL_NAME),
        (
            {"tools": [{"type": "web_search_preview"}], "tool_choice": {"type": "web_search_preview"}},
            [SEARCH_TOOL_NAME],
            SEARCH_TOOL_NAME,
        ),
    ],
    ids=[
        "options",
        "options beside a client function",
        "options beside a hosted tool",
        "options with a forced search",
        "forced search",
        "forced search preview",
    ],
)
async def test_bedrock_claude_chat_runs_the_search_the_client_asked_for_and_forces_it_only_once(
    model: str,
    search_ask: dict[str, object],
    offered: list[str],
    forced: str | None,
    bedrock_search_interception: respx.Route,
    respx_mock: respx.MockRouter,
):
    claude: Final = _claude_on_bedrock(respx_mock, model)

    response: Final = await litellm.acompletion(
        model=model, messages=NEWS_QUESTION, aws_region_name="us-east-1", **search_ask
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert [_bedrock_tools_and_choice(body) for body in request_bodies(claude)] == [(offered, forced), (offered, None)]
    assert bedrock_search_interception.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_params",
    [
        {"additional_drop_params": ["web_search_options"]},
        {"drop_params": True},
        {"drop_params": True, "tool_choice": "none"},
        {"drop_params": True, "tools": [WEATHER_FUNCTION_TOOL], "tool_choice": "required"},
    ],
    ids=["named drop", "drop_params", "drop_params and no tools", "drop_params and a forced function"],
)
async def test_bedrock_claude_chat_does_not_add_a_search_to_a_request_that_drops_web_search_options(
    request_params: dict[str, object], bedrock_search_interception: respx.Route, respx_mock: respx.MockRouter
):
    claude: Final = _claude_on_bedrock(respx_mock, _CONVERSE_CLAUDE, searches=False)

    response: Final = await litellm.acompletion(
        model=_CONVERSE_CLAUDE,
        messages=NEWS_QUESTION,
        aws_region_name="us-east-1",
        web_search_options={},
        **request_params,
    )

    assert response.choices[0].message.content == FINAL_ANSWER
    assert SEARCH_TOOL_NAME not in claude.calls.last.request.content.decode()
    assert (claude.call_count, bedrock_search_interception.call_count) == (1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_params",
    [
        {"stream": True},
        {"tool_choice": "none"},
        {"tools": [WEATHER_FUNCTION_TOOL], "tool_choice": "required"},
        {
            "tools": [WEATHER_FUNCTION_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        },
    ],
    ids=["streamed", "no tools", "any client function", "one client function"],
)
async def test_web_search_options_stay_refused_when_the_request_leaves_no_room_for_a_search(
    request_params: dict[str, object], bedrock_search_interception: respx.Route
):
    with pytest.raises(litellm.UnsupportedParamsError, match="web_search_options"):
        await litellm.acompletion(
            model=_CONVERSE_CLAUDE,
            messages=NEWS_QUESTION,
            aws_region_name="us-east-1",
            web_search_options={},
            **request_params,
        )

    assert bedrock_search_interception.call_count == 0


async def _web_search_options_request_after_tool_permission(
    rules: list[dict[str, str]], on_disallowed_action: Literal["block", "rewrite"]
) -> dict[str, object]:
    guardrail: Final = ToolPermissionGuardrail(
        guardrail_name="tools",
        rules=rules,
        default_action="deny",
        on_disallowed_action=on_disallowed_action,
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )
    return await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data={"model": _CONVERSE_CLAUDE, "messages": NEWS_QUESTION, "web_search_options": {}, "metadata": {}},
        call_type="acompletion",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("on_disallowed_action", ["block", "rewrite"])
@pytest.mark.parametrize(
    "rules",
    [
        [{"id": "no_search", "tool_type": "^web_search$", "decision": "deny"}],
        [{"id": "own_function", "tool_name": "^get_weather$", "decision": "allow"}],
    ],
    ids=["denied by rule", "denied by default"],
)
async def test_web_search_options_stay_refused_when_the_tool_permission_guardrail_denies_web_search(
    rules: list[dict[str, str]],
    on_disallowed_action: Literal["block", "rewrite"],
    bedrock_search_interception: respx.Route,
):
    request: Final = await _web_search_options_request_after_tool_permission(rules, on_disallowed_action)

    with pytest.raises(litellm.UnsupportedParamsError, match="web_search_options"):
        await litellm.acompletion(**request, aws_region_name="us-east-1")

    assert bedrock_search_interception.call_count == 0


@pytest.mark.asyncio
async def test_web_search_options_search_when_the_tool_permission_guardrail_allows_web_search(
    bedrock_search_interception: respx.Route, respx_mock: respx.MockRouter
):
    _claude_on_bedrock(respx_mock, _CONVERSE_CLAUDE)
    request: Final = await _web_search_options_request_after_tool_permission(
        [{"id": "search", "tool_type": "^web_search$", "decision": "allow"}], "block"
    )

    response: Final = await litellm.acompletion(**request, aws_region_name="us-east-1")

    assert response.choices[0].message.content == FINAL_ANSWER
    assert bedrock_search_interception.call_count == 1


@pytest.mark.asyncio
async def test_a_forced_search_is_refused_rather_than_dropped_when_the_model_takes_no_tool_choice(
    bedrock_search_interception: respx.Route,
):
    with pytest.raises(litellm.BadRequestError, match="web_search"):
        await litellm.acompletion(
            model="bedrock/converse/us.deepseek.r1-v1:0",
            messages=NEWS_QUESTION,
            aws_region_name="us-east-1",
            tools=[_HOSTED_SEARCH],
            tool_choice=_HOSTED_SEARCH,
            drop_params=True,
        )

    assert bedrock_search_interception.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["bedrock/claude_platform/claude-haiku-4-5", "bedrock/converse/us.amazon.nova-premier-v1:0"]
)
async def test_bedrock_routes_that_search_on_their_own_keep_web_search_options(model: str):
    converted: Final = await WebSearchInterceptionLogger(enabled_providers=["bedrock"]).async_pre_call_deployment_hook(
        {"model": model, "custom_llm_provider": "bedrock", "messages": NEWS_QUESTION, "web_search_options": {}},
        CallTypes.acompletion,
    )

    assert converted is None
