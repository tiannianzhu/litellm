import asyncio
import base64
import copy
import json
import time
from collections.abc import AsyncIterator
from contextlib import nullcontext
from copy import deepcopy
from itertools import chain
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.hosted_vllm.chat.transformation import HostedVLLMChatConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse

NATIVE_REASONING_CONFIG = {
    "levels": {"high": ["medium", "high"], "max": ["xhigh", "max"]},
    "disabled": "reject",
}
NATIVE_DEFAULT_REASONING_CONFIG = {}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("dependent_options", [False, True])
@pytest.mark.parametrize("tools_state", ["empty", "absent", "nonempty"])
@pytest.mark.asyncio
async def test_hosted_vllm_omits_empty_tools_at_http_edge(
    asynchronous: bool, dependent_options: bool, tools_state: str
) -> None:
    requests: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    tools: Final = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    messages: Final = [
        {"role": "user", "content": "Look up x"},
        {"role": "assistant", "tool_calls": [
            {"id": "call_123", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_123", "content": "OK"},
        {"role": "user", "content": "Say OK"},
    ]
    options: Final = {
        **({} if tools_state == "absent" else {"tools": [] if tools_state == "empty" else tools}),
        **({"tool_choice": "required", "parallel_tool_calls": False} if dependent_options else {}),
    }

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request)
        return httpx.Response(200, json={
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        })

    if asynchronous:
        async_client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
        try:
            await litellm.acompletion(
                model="hosted_vllm/test", api_base="https://upstream.test/v1", api_key="test-key",
                messages=messages, client=async_client, **options,
            )
        finally:
            await async_client.close()
    else:
        with httpx.Client(transport=httpx.MockTransport(respond)) as sync_client:
            litellm.completion(
                model="hosted_vllm/test", api_base="https://upstream.test/v1", api_key="test-key",
                messages=messages, client=HTTPHandler(client=sync_client), **options,
            )
    sent: Final = requests.get_nowait()
    assert str(sent.url) == "https://upstream.test/v1/chat/completions"
    assert json.loads(sent.content) == {
        "model": "test", "messages": messages,
        **({"tools": tools} if tools_state == "nonempty" else {}),
        **({"tool_choice": "required"} if dependent_options and tools_state == "nonempty" else {}),
        **({"parallel_tool_calls": False} if dependent_options and tools_state != "empty" else {}),
    }


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=False)
async def test_hosted_vllm_prefetches_pdf_urls_without_downloading_video_files(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    video_url: Final = "https://media.example.test/video.mp4"
    formatted_video_url: Final = "https://media.example.test/watch"
    pdf_url: Final = "https://media.example.test/report.pdf"
    pdf_bytes: Final = b"%PDF-1.7\nreport"
    video_download: Final = respx_mock.get(video_url).respond(
        200, headers={"content-type": "video/mp4"}, content=b"video"
    )
    formatted_video_download: Final = respx_mock.get(formatted_video_url).respond(
        200, headers={"content-type": "video/mp4"}, content=b"video"
    )

    async def serve_pdf(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=pdf_bytes)

    pdf_download: Final = respx_mock.get(pdf_url).mock(side_effect=serve_pdf)
    request: Final = await HostedVLLMChatConfig().async_transform_request(
        model="test-model",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "file", "file": {"file_id": video_url}},
                    {"type": "file", "file": {"file_id": formatted_video_url, "format": "video/mp4"}},
                    {"type": "file", "file": {"file_id": pdf_url}},
                ],
            }
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert video_download.call_count == 0
    assert formatted_video_download.call_count == 0
    assert pdf_download.call_count == 1
    assert request["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_url}},
                {"type": "video_url", "video_url": {"url": formatted_video_url}},
                {
                    "type": "file",
                    "file": {
                        "file_data": f"data:application/pdf;base64,{base64.b64encode(pdf_bytes).decode()}",
                        "filename": "my_file.pdf",
                    },
                },
            ],
        }
    ]


def test_hosted_vllm_chat_transformation_file_url():
    config = HostedVLLMChatConfig()
    video_url = "https://example.com/video.mp4"
    video_data = f"data:video/mp4;base64,{video_url}"
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_data": video_data,
                    },
                }
            ],
        }
    ]
    transformed_response = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert transformed_response["messages"] == [
        {
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": video_data}}],
        }
    ]


def test_hosted_vllm_supports_reasoning_effort():
    config = HostedVLLMChatConfig()
    supported_params = config.get_supported_openai_params(model="hosted_vllm/gpt-oss-120b")
    assert "reasoning_effort" in supported_params
    optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high"},
        optional_params={},
        model="hosted_vllm/gpt-oss-120b",
        drop_params=False,
    )
    assert optional_params["reasoning_effort"] == "high"


@pytest.mark.parametrize("strict", [True, False])
def test_hosted_vllm_tool_schema_preserves_constraints(strict: bool) -> None:
    config: Final = HostedVLLMChatConfig()
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "run_task",
                "strict": strict,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "strict": {"type": "boolean"},
                        "options": {
                            "type": "object",
                            "properties": {"value": {"type": "string"}},
                            "required": ["value"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["strict", "options"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    original_tools: Final = deepcopy(tools)
    mapped_params: Final = config.map_openai_params(
        non_default_params={"tools": tools},
        optional_params={},
        model="hosted_vllm/test-model",
        drop_params=False,
    )

    assert mapped_params["tools"] == original_tools
    assert tools == original_tools


def test_hosted_vllm_custom_tool_schema_is_converted_preserving_constraints():
    config = HostedVLLMChatConfig()
    tools = [
        {
            "type": "custom",
            "name": "run_task",
            "input_schema": {
                "type": "object",
                "properties": {"strict": {"type": "boolean"}},
                "required": ["strict"],
                "additionalProperties": False,
            },
        }
    ]

    mapped_params = config.map_openai_params(
        non_default_params={"tools": tools},
        optional_params={},
        model="hosted_vllm/test-model",
        drop_params=False,
    )

    mapped_tool = mapped_params["tools"][0]
    assert mapped_tool["type"] == "function"
    assert "strict" not in mapped_tool["function"]
    assert mapped_tool["function"]["parameters"] == tools[0]["input_schema"]


def _hosted_vllm_sse_chunk(choices, created, usage=None, system_fingerprint=None):
    payload = {
        "id": "chatcmpl-fixture",
        "object": "chat.completion.chunk",
        "created": created,
        "model": "fixture",
        "choices": choices,
    }
    if usage is not None:
        payload["usage"] = usage
    if system_fingerprint is not None:
        payload["system_fingerprint"] = system_fingerprint
    return f"data: {json.dumps(payload)}\n\n"


def _hosted_vllm_multi_choice_sse(finish_reason, tool_and_finish_share_chunk):
    tool_delta = {
        "tool_calls": [
            {
                "index": 0,
                "id": "call_fixture",
                "type": "function",
                "function": {"name": "echo", "arguments": '{"strict":true}'},
            }
        ]
    }
    text_delta = {"content": "hello", "tool_calls": []}
    tool_choice = {
        "index": 1,
        "delta": tool_delta,
        "finish_reason": finish_reason if tool_and_finish_share_chunk else None,
    }
    text_choice = {"index": 0, "delta": text_delta, "finish_reason": None}
    text_finish = {"index": 0, "delta": {}, "finish_reason": "stop"}
    tool_finish = {"index": 1, "delta": {}, "finish_reason": finish_reason}
    first_chunk = _hosted_vllm_sse_chunk([tool_choice, text_choice], created=1, system_fingerprint="fp-fixture")
    usage_chunk = _hosted_vllm_sse_chunk(
        [], created=3, usage={"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    )
    return (
        first_chunk
        + _hosted_vllm_sse_chunk([text_finish], created=2)
        + ("" if tool_and_finish_share_chunk else _hosted_vllm_sse_chunk([tool_finish], created=4))
        + usage_chunk
        + "data: [DONE]\n\n"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "contents, should_raise",
    [(("repeat",) * 5, True), (("ab",) * 5, False), (("one", "two", "three", "four", "five"), False)],
    ids=["repetition", "short-tokens", "distinct-text"],
)
async def test_hosted_vllm_streaming_repetition_guard(
    monkeypatch: pytest.MonkeyPatch, async_mode: bool, contents: tuple[str, ...], should_raise: bool
) -> None:
    monkeypatch.setattr(litellm, "REPEATED_STREAMING_CHUNK_LIMIT", 3)
    stream_body: Final = (
        "".join(
            _hosted_vllm_sse_chunk([{"index": 0, "delta": {"content": content}, "finish_reason": None}], created=1)
            for content in contents
        )
        + _hosted_vllm_sse_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}], created=1)
        + "data: [DONE]\n\n"
    )

    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream_body)

    request: Final = {
        "model": "hosted_vllm/fixture",
        "messages": [{"role": "user", "content": "echo"}],
        "api_base": "https://fixture.invalid/v1",
        "api_key": "fixture",
        "stream": True,
    }
    expectation: Final = (
        pytest.raises(litellm.exceptions.MidStreamFallbackError, match="repeating the same chunk")
        if should_raise
        else nullcontext()
    )
    if async_mode:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as async_transport:
            async_handler: Final = AsyncHTTPHandler()
            await async_handler.client.aclose()
            async_handler.client = async_transport
            async_stream: Final = await litellm.acompletion(**request, client=async_handler)
            with expectation:
                async_chunks: Final = [chunk async for chunk in async_stream]
                assert "".join(chunk.choices[0].delta.content or "" for chunk in async_chunks) == "".join(contents)
    else:
        with httpx.Client(transport=httpx.MockTransport(respond)) as sync_transport:
            sync_stream: Final = litellm.completion(**request, client=HTTPHandler(client=sync_transport))
            with expectation:
                sync_chunks: Final = list(sync_stream)
                assert "".join(chunk.choices[0].delta.content or "" for chunk in sync_chunks) == "".join(contents)


def _stream_choice_sequence(chunks):
    return [
        [
            (choice.index, choice.delta.content, bool(choice.delta.tool_calls), choice.finish_reason)
            for choice in chunk.choices
        ]
        for chunk in chunks
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
async def test_hosted_vllm_reasoning_only_stream_closes_think_tags(async_mode: bool, finish_reason: str) -> None:
    stream_body: Final = (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-fixture",
                    "model": "fixture",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "choices": [choice],
                }
            )
            + "\n\n"
            for choice in (
                {"index": 0, "delta": {"reasoning_content": "Think carefully"}, "finish_reason": None},
                {"index": 0, "delta": {}, "finish_reason": finish_reason},
            )
        )
        + "data: [DONE]\n\n"
    )

    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream_body)

    handler: Final = (
        AsyncHTTPHandler(transport=httpx.MockTransport(respond))
        if async_mode
        else HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    )
    request: Final = {
        "model": "hosted_vllm/fixture",
        "messages": [{"role": "user", "content": "Think"}],
        "api_base": "https://fixture.invalid/v1",
        "api_key": "fixture",
        "stream": True,
        "merge_reasoning_content_in_choices": True,
    }
    try:
        stream: Final = (
            await litellm.acompletion(**request, client=handler)
            if async_mode
            else litellm.completion(**request, client=handler)
        )
        chunks: Final = tuple([chunk async for chunk in stream]) if async_mode else tuple(stream)
    finally:
        if isinstance(handler, AsyncHTTPHandler):
            await handler.client.aclose()
        else:
            handler.client.close()

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == (
        "<think>Think carefully</think>"
    )
    assert tuple(
        chunk.choices[0].finish_reason
        for chunk in chunks
        if chunk.choices and chunk.choices[0].finish_reason is not None
    ) == (finish_reason,)


def _assert_hosted_vllm_multi_choice_stream(chunks, finish_reason, tool_and_finish_share_chunk):
    tool_finish_reason = "tool_calls" if finish_reason == "stop" else finish_reason
    assert _stream_choice_sequence(chunks) == [
        [(1, None, True, tool_finish_reason if tool_and_finish_share_chunk else None), (0, "hello", False, None)],
        [(0, None, False, "stop")],
    ] + ([] if tool_and_finish_share_chunk else [[(1, None, False, tool_finish_reason)]]) + [[]]
    assert [usage.total_tokens for chunk in chunks if (usage := getattr(chunk, "usage", None)) is not None] == [3]
    assert {chunk.created for chunk in chunks} == {chunks[0].created}
    assert [chunk.system_fingerprint for chunk in chunks] == ["fp-fixture"] * len(chunks)


@pytest.mark.parametrize(
    "finish_reason, tool_and_finish_share_chunk",
    [
        ("stop", True),
        ("stop", False),
        ("length", False),
        ("content_filter", False),
    ],
)
def test_hosted_vllm_sync_multi_choice_stream_keeps_every_terminal(finish_reason, tool_and_finish_share_chunk):
    stream_body = _hosted_vllm_multi_choice_sse(finish_reason, tool_and_finish_share_chunk)

    def respond(_request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream_body)

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        stream = litellm.completion(
            model="hosted_vllm/fixture",
            messages=[{"role": "user", "content": "echo"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            stream=True,
            stream_options={"include_usage": True},
            n=2,
            client=HTTPHandler(client=transport),
        )
        chunks = list(stream)

    _assert_hosted_vllm_multi_choice_stream(chunks, finish_reason, tool_and_finish_share_chunk)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "finish_reason, tool_and_finish_share_chunk",
    [
        ("stop", True),
        ("stop", False),
        ("length", False),
        ("content_filter", False),
    ],
)
async def test_hosted_vllm_async_multi_choice_stream_keeps_every_terminal(finish_reason, tool_and_finish_share_chunk):
    stream_body = _hosted_vllm_multi_choice_sse(finish_reason, tool_and_finish_share_chunk)

    async def respond(_request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream_body)

    client = AsyncHTTPHandler()
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream = await litellm.acompletion(
            model="hosted_vllm/fixture",
            messages=[{"role": "user", "content": "echo"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            stream=True,
            stream_options={"include_usage": True},
            n=2,
            client=client,
        )
        chunks = [chunk async for chunk in stream]
    finally:
        await client.client.aclose()

    _assert_hosted_vllm_multi_choice_stream(chunks, finish_reason, tool_and_finish_share_chunk)


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 2])
async def test_hosted_vllm_legacy_function_stream_preserves_each_choice(n: int) -> None:
    tool: Final = {"index": 0, "type": "function", "function": {"name": "echo", "arguments": '{"strict":true}'}}
    stream_body: Final = (
        _hosted_vllm_sse_chunk([{"index": 0, "delta": {"tool_calls": [tool]}, "finish_reason": "stop"}], created=1)
        + "data: [DONE]\n\n"
        if n == 1
        else _hosted_vllm_multi_choice_sse("stop", False)
    )

    def respond(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=stream_body)

    client: Final = AsyncHTTPHandler()
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        stream: Final = await litellm.acompletion(
            model="hosted_vllm/fixture",
            messages=[{"role": "user", "content": "echo"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            stream=True,
            n=n,
            functions=[{"name": "echo", "parameters": {"type": "object", "properties": {}}}],
            client=client,
        )
        chunks: Final = [chunk async for chunk in stream]
    finally:
        await client.client.aclose()

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in chunks))
    expected: Final = ((0, "function_call"),) if n == 1 else ((0, "stop"), (1, "function_call"))
    assert tuple((choice.index, choice.finish_reason) for choice in choices if choice.finish_reason) == expected
    assert "".join(choice.delta.content or "" for choice in choices if choice.index == 0) == ("" if n == 1 else "hello")
    functions: Final = tuple(choice.delta.function_call for choice in choices if choice.delta.function_call is not None)
    assert tuple((function.name, function.arguments) for function in functions) == (("echo", '{"strict":true}'),)
    assert all(choice.delta.tool_calls is None for choice in choices)


def test_hosted_vllm_supports_thinking():
    """
    Test that hosted_vllm supports the 'thinking' parameter.

    Anthropic-style thinking is converted to OpenAI-style reasoning_effort
    since vLLM is OpenAI-compatible.

    Related issue: https://github.com/BerriAI/litellm/issues/19761
    """
    config = HostedVLLMChatConfig()
    supported_params = config.get_supported_openai_params(model="hosted_vllm/GLM-4.6-FP8")
    assert "thinking" in supported_params

    # Test thinking below the low threshold -> "minimal"
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {
                "type": "enabled",
                "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET - 1,
            }
        },
        optional_params={},
        model="hosted_vllm/GLM-4.6-FP8",
        drop_params=False,
    )
    assert "thinking" not in optional_params  # thinking should NOT be passed
    assert optional_params["reasoning_effort"] == "minimal"

    # Test thinking with high budget_tokens -> "high"
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {
                "type": "enabled",
                "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
            }
        },
        optional_params={},
        model="hosted_vllm/GLM-4.6-FP8",
        drop_params=False,
    )
    assert optional_params["reasoning_effort"] == "high"

    # Test that existing reasoning_effort is not overwritten
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {
                "type": "enabled",
                "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
            },
            "reasoning_effort": "low",
        },
        optional_params={},
        model="hosted_vllm/GLM-4.6-FP8",
        drop_params=False,
    )
    assert optional_params["reasoning_effort"] == "low"


def _vllm_chunk(choice: dict[str, object] | None, **top_level: object) -> str:
    choices: Final = [] if choice is None else [choice]
    return "data: " + json.dumps(
        {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "m", "choices": choices, **top_level}
    )


PROMPT_FIELDS: Final = frozenset({"prompt_token_ids", "prompt_text"})


def _hosted_vllm_stream(*, prompt_on_choiceless_chunk: bool = False, **prompt_fields: object) -> CustomStreamWrapper:
    prefix: Final = (_vllm_chunk(None, **prompt_fields),) if prompt_on_choiceless_chunk else ()
    first_choice_fields: Final = {} if prompt_on_choiceless_chunk else prompt_fields
    sse_lines: Final = (
        *prefix,
        _vllm_chunk(
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}, **first_choice_fields
        ),
        _vllm_chunk({"index": 0, "delta": {"content": "Hi"}, "finish_reason": None, "token_ids": [9707]}),
        _vllm_chunk({"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}),
        "data: [DONE]",
    )
    logging_obj: Final = Logging(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    return CustomStreamWrapper(
        completion_stream=HostedVLLMChatConfig().get_model_response_iterator(
            streaming_response=iter(sse_lines), sync_stream=True, json_mode=False
        ),
        model="m",
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
    )


@pytest.mark.parametrize("prompt_on_choiceless_chunk", [False, True])
def test_hosted_vllm_stream_keeps_prompt_fields_on_the_first_choice_and_in_the_built_response(
    prompt_on_choiceless_chunk: bool,
) -> None:
    prompt_fields: Final = {"prompt_token_ids": [151644, 872, 198, 151645], "prompt_text": "<|im_start|>user\nhi<|im_end|>"}

    chunks: Final = list(_hosted_vllm_stream(prompt_on_choiceless_chunk=prompt_on_choiceless_chunk, **prompt_fields))
    built: Final = litellm.stream_chunk_builder(chunks=chunks)

    assert tuple(chunk.model_dump(include=PROMPT_FIELDS) for chunk in chunks) == (prompt_fields, {}, {})
    assert built is not None
    assert built.model_dump(include=PROMPT_FIELDS) == prompt_fields


def test_hosted_vllm_stream_leaves_out_the_null_prompt_fields_vllm_sends_when_they_were_not_asked_for():
    chunks: Final = list(_hosted_vllm_stream(prompt_token_ids=None, prompt_text=None))

    assert tuple(chunk.model_dump(include=PROMPT_FIELDS) for chunk in chunks) == ({}, {}, {})


VLLM_REQUEST_METRICS: Final = {"tokens_per_second": 188.22, "time_to_first_token_ms": 40.09, "queue_time_ms": 0.19}


def _vllm_metrics_sse_lines(metrics: object) -> tuple[str, ...]:
    return (
        _vllm_chunk({"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}),
        _vllm_chunk({"index": 0, "delta": {}, "finish_reason": "stop"}),
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "model": "m",
                "choices": [],
                "metrics": metrics,
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }
        ),
        "data: [DONE]",
    )


async def _async_lines(lines: tuple[str, ...]) -> AsyncIterator[str]:
    for line in lines:
        yield line


async def _collected_hosted_vllm_stream_with_request_metrics(
    sync_stream: bool, metrics: object, include_usage: bool
) -> list[litellm.ModelResponseStream]:
    lines: Final = _vllm_metrics_sse_lines(metrics)
    logging_obj: Final = Logging(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    stream: Final = CustomStreamWrapper(
        completion_stream=HostedVLLMChatConfig().get_model_response_iterator(
            streaming_response=iter(lines) if sync_stream else _async_lines(lines),
            sync_stream=sync_stream,
            json_mode=False,
        ),
        model="m",
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
        stream_options={"include_usage": include_usage},
    )
    return list(stream) if sync_stream else [chunk async for chunk in stream]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_stream", [True, False], ids=["sync", "async"])
async def test_hosted_vllm_stream_keeps_the_request_metrics_on_the_final_usage_chunk_and_in_the_built_response(
    sync_stream: bool,
):
    chunks: Final = await _collected_hosted_vllm_stream_with_request_metrics(
        sync_stream, VLLM_REQUEST_METRICS, include_usage=True
    )
    built: Final = litellm.stream_chunk_builder(chunks=chunks)

    assert chunks[-1].usage is not None
    assert [chunk.model_dump().get("metrics") for chunk in chunks] == [None] * (len(chunks) - 1) + [
        VLLM_REQUEST_METRICS
    ]
    assert built is not None
    assert built.model_dump().get("metrics") == VLLM_REQUEST_METRICS


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_stream", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    "metrics, include_usage",
    [(None, True), (VLLM_REQUEST_METRICS, False)],
    ids=["null-metrics", "usage-not-requested"],
)
async def test_hosted_vllm_stream_sends_no_request_metrics_without_a_usage_chunk_or_a_value(
    sync_stream: bool, metrics: object, include_usage: bool
):
    chunks: Final = await _collected_hosted_vllm_stream_with_request_metrics(sync_stream, metrics, include_usage)

    assert [chunk.model_dump().get("metrics") for chunk in chunks] == [None] * len(chunks)


def test_hosted_vllm_reasoning_content_kept_and_thinking_blocks_removed():
    """
    Test that reasoning_content on assistant messages is forwarded to vLLM
    while thinking_blocks are removed and content stays a string.
    """
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "user",
            "content": "Hello",
        },
        {
            "role": "assistant",
            "content": "Here is my answer.",
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Let me reason about this...",
                    "signature": "abc123",
                }
            ],
            "reasoning_content": "Let me reason about this...",
        },
        {
            "role": "user",
            "content": "Follow up question",
        },
    ]
    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assistant_msg = transformed["messages"][1]
    assert assistant_msg["role"] == "assistant"
    assert isinstance(assistant_msg["content"], str)
    assert assistant_msg["content"] == "Here is my answer."
    assert "thinking_blocks" not in assistant_msg
    assert assistant_msg["reasoning_content"] == "Let me reason about this..."


def test_hosted_vllm_sends_empty_content_for_an_assistant_turn_with_only_signed_thinking_blocks() -> None:
    transformed = HostedVLLMChatConfig().transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=[
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": None,
                "thinking_blocks": [{"type": "thinking", "thinking": "", "signature": "abc123"}],
            },
            {"role": "user", "content": "Follow up question"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert transformed["messages"][1] == {"role": "assistant", "content": ""}, transformed["messages"]


@pytest.mark.parametrize(
    ("reasoning_content", "expected"),
    [
        ("step one, then step two", "step one, then step two"),
        ("", ""),
        (None, "absent"),
        (42, "absent"),
        (["step one", "step two"], "absent"),
        ({"text": "step one"}, "absent"),
    ],
)
def test_hosted_vllm_forwards_only_string_reasoning_content(reasoning_content, expected):
    config = HostedVLLMChatConfig()
    transformed = config.transform_request(
        model="hosted_vllm/qwen3",
        messages=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi", "reasoning_content": reasoning_content},
            {"role": "user", "content": "Again"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assistant_msg = transformed["messages"][1]
    assert assistant_msg.get("reasoning_content", "absent") == expected
    assert assistant_msg["content"] == "Hi"


def test_hosted_vllm_thinking_blocks_with_list_content():
    """
    Test thinking_blocks are removed and assistant content list is converted
    to a string.
    """
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Response text"}],
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Step 1 reasoning",
                    "signature": "sig1",
                },
                {
                    "type": "thinking",
                    "thinking": "Step 2 reasoning",
                    "signature": "sig2",
                },
            ],
        },
    ]
    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assistant_msg = transformed["messages"][0]
    assert isinstance(assistant_msg["content"], str)
    assert assistant_msg["content"] == "Response text"
    assert "thinking_blocks" not in assistant_msg


def test_hosted_vllm_assistant_structured_content_is_preserved():
    config = HostedVLLMChatConfig()
    image_block = {
        "type": "image_url",
        "image_url": {"url": "https://example.com/image.png"},
    }
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Here is the image"}, image_block],
        },
    ]

    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_msg = transformed["messages"][0]
    assert assistant_msg["content"] == [
        {"type": "text", "text": "Here is the image"},
        image_block,
    ]


def test_hosted_vllm_assistant_tool_use_content_becomes_tool_calls():
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Boston"},
                }
            ],
        },
    ]

    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_msg = transformed["messages"][0]
    assert assistant_msg["content"] == ""
    assert assistant_msg["tool_calls"] == [
        {
            "id": "toolu_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": json.dumps({"city": "Boston"}),
            },
        }
    ]


def test_hosted_vllm_assistant_tool_use_does_not_duplicate_existing_tool_calls():
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Boston"},
                }
            ],
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Boston"}),
                    },
                }
            ],
        },
    ]

    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_msg = transformed["messages"][0]
    assert assistant_msg["content"] == ""
    assert assistant_msg["tool_calls"] == [
        {
            "id": "toolu_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": json.dumps({"city": "Boston"}),
            },
        }
    ]


def test_hosted_vllm_transform_request_leaves_the_caller_messages_untouched() -> None:
    video_url: Final = "https://example.com/clip.mp4"
    messages: Final[list[AllMessageValues]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Where was this clip filmed, and what is the weather there?"},
                {"type": "file", "file": {"file_id": video_url, "format": "video/mp4"}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "It was filmed in Boston. Checking the weather."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Boston"}},
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "The skyline is Boston.", "signature": "sig1"}],
            "reasoning_content": [{"type": "text", "text": "The skyline is Boston."}],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny, 21C"},
    ]
    snapshot: Final = copy.deepcopy(messages)

    transformed: Final = HostedVLLMChatConfig().transform_request(
        model="hosted_vllm/qwen3-vl", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert transformed["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Where was this clip filmed, and what is the weather there?"},
                {"type": "video_url", "video_url": {"url": video_url}},
            ],
        },
        {
            "role": "assistant",
            "content": "It was filmed in Boston. Checking the weather.",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": json.dumps({"city": "Boston"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny, 21C"},
    ]
    assert messages == snapshot


def test_hosted_vllm_custom_tools_are_converted_to_function_tools():
    config = HostedVLLMChatConfig()
    optional_params = config.map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "custom",
                    "custom": {
                        "name": "apply_patch",
                        "description": "Apply text patch",
                        "format": {
                            "type": "grammar",
                            "grammar": {"syntax": "lark", "definition": "start: /.*/"},
                        },
                    },
                }
            ]
        },
        optional_params={},
        model="hosted_vllm/gpt-oss-120b",
        drop_params=False,
    )

    tools = optional_params["tools"]
    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "apply_patch"
    assert tools[0]["function"]["description"] == "Apply text patch"
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert "input" in tools[0]["function"]["parameters"]["properties"]


def test_hosted_vllm_custom_tools_use_top_level_input_schema():
    config = HostedVLLMChatConfig()
    input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    optional_params = config.map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "custom",
                    "name": "search",
                    "description": "Search docs",
                    "input_schema": input_schema,
                }
            ]
        },
        optional_params={},
        model="hosted_vllm/gpt-oss-120b",
        drop_params=False,
    )

    tools = optional_params["tools"]
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "search"
    assert tools[0]["function"]["description"] == "Search docs"
    assert tools[0]["function"]["parameters"] == input_schema


def _transform_vllm_chat_response(choice_extras: dict[str, object]) -> ModelResponse:
    payload: Final = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "glm",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "1, 2, 3, 4"},
                "logprobs": None,
                "finish_reason": "stop",
                **choice_extras,
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
    raw_response: Final = httpx.Response(
        200, json=payload, request=httpx.Request("POST", "http://vllm.local/v1/chat/completions")
    )
    return HostedVLLMChatConfig().transform_response(
        model="hosted_vllm/glm",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )


@pytest.mark.parametrize(
    "choice_extras",
    [
        {"stop_reason": ", 5", "token_ids": [16, 11, 220]},
        {"stop_reason": 128009},
        {"stop_reason": None},
    ],
)
def test_hosted_vllm_keeps_vllm_choice_fields_on_the_choice(choice_extras: dict[str, object]):
    response: Final = _transform_vllm_chat_response(choice_extras)

    dumped_choice: Final[dict[str, dict[str, object]]] = json.loads(response.model_dump_json())["choices"][0]
    for field, value in choice_extras.items():
        assert dumped_choice[field] == value
        assert dumped_choice["provider_specific_fields"][field] == value


def test_hosted_vllm_does_not_invent_vllm_choice_fields():
    response: Final = _transform_vllm_chat_response({})

    dumped_choice: Final[dict[str, object]] = json.loads(response.model_dump_json())["choices"][0]
    assert "stop_reason" not in dumped_choice
    assert "token_ids" not in dumped_choice


def _strict_weather_tool() -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }


def test_hosted_vllm_tools_preserve_constraints_without_touching_the_callers_tool() -> None:
    tools: Final = [_strict_weather_tool()]
    tools_before: Final = deepcopy(tools)

    optional_params: Final = HostedVLLMChatConfig().map_openai_params(
        non_default_params={"tools": tools}, optional_params={}, model="gpt-oss-120b", drop_params=False
    )

    assert optional_params["tools"] == tools_before
    assert tools == tools_before


def _hosted_vllm_chat_effort(params: dict[str, object], model_info: dict[str, object]) -> object:
    sent: Final[list[object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        sent.append(body.get("reasoning_effort"))
        assert "reasoning_effort_config" not in body
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-fixture",
                "object": "chat.completion",
                "created": 1,
                "model": "fixture",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        litellm.completion(
            model="hosted_vllm/fixture",
            messages=[{"role": "user", "content": "fixture"}],
            api_base="https://fixture.invalid/v1",
            api_key="fixture",
            client=HTTPHandler(client=client),
            model_info=model_info,
            drop_params=True,
            **params,
        )
    (effort,) = sent
    return effort


@pytest.mark.parametrize(
    ("params", "policy", "expected"),
    [
        ({"reasoning_effort": "xhigh"}, NATIVE_REASONING_CONFIG, "max"),
        ({}, NATIVE_DEFAULT_REASONING_CONFIG, "high"),
        ({"additional_drop_params": ["reasoning_effort"]}, NATIVE_DEFAULT_REASONING_CONFIG, "high"),
        ({"reasoning_effort": {"effort": "xhigh", "summary": "auto"}}, NATIVE_DEFAULT_REASONING_CONFIG, "max"),
        ({"reasoning_effort": "medium"}, NATIVE_DEFAULT_REASONING_CONFIG, "high"),
        ({"reasoning_effort": "none"}, NATIVE_DEFAULT_REASONING_CONFIG, "none"),
        ({"thinking": {"type": "enabled", "budget_tokens": 1}}, NATIVE_DEFAULT_REASONING_CONFIG, "low"),
        (
            {"thinking": {"type": "enabled", "budget_tokens": 1}, "reasoning_effort": "max"},
            NATIVE_DEFAULT_REASONING_CONFIG,
            "max",
        ),
    ],
)
def test_hosted_vllm_reasoning_config(params: dict[str, object], policy: dict[str, object], expected: str) -> None:
    assert _hosted_vllm_chat_effort(params, {"reasoning_effort": policy}) == expected


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"reasoning_effort": "none"}, "always has reasoning enabled"),
        ({"reasoning_effort": "turbo"}, "Unsupported reasoning effort 'turbo'"),
        ({"extra_body": {"reasoning_effort": "none"}}, "Send reasoning controls as request fields"),
    ],
)
def test_hosted_vllm_policy_checks_original_reasoning_before_filtering(params: dict[str, object], error: str) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match=error):
        _hosted_vllm_chat_effort(
            {**params, "additional_drop_params": ["reasoning_effort_config", "reasoning_effort"]},
            {"reasoning_effort": NATIVE_REASONING_CONFIG, "reasoning_effort_levels": ["high", "max"]},
        )


@pytest.mark.parametrize("default", [None, "max"])
def test_hosted_vllm_rejects_model_specific_reasoning_defaults(default: str | None) -> None:
    with pytest.raises(litellm.APIConnectionError, match="Extra inputs are not permitted"):
        _hosted_vllm_chat_effort({}, {"reasoning_effort": {"default": default}})
