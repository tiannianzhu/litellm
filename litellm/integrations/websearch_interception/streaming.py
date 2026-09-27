import asyncio
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping, Sequence
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal, cast

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.constants import LITELLM_WEB_SEARCH_TOOL_NAME
from litellm.cost_calculator import BaseTokenUsageProcessor
from litellm.integrations.websearch_interception.handler import SEARCH_LIMIT_REACHED, WebSearchInterceptionLogger
from litellm.integrations.websearch_interception.transformation import WebSearchTransformation
from litellm.litellm_core_utils.agentic_followup_kwargs import build_agentic_followup_kwargs
from litellm.litellm_core_utils.chat_completion_agentic_loop import (
    agentic_loop_settings,
    check_agentic_loop_safety,
    filter_followup_kwargs,
    with_agentic_loop_metadata,
)
from litellm.litellm_core_utils.core_helpers import (
    UPSTREAM_USAGE_COST,
    billed_usage_cost,
    finite_cost,
    stamp_litellm_bill_on_usage,
)
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.llms.anthropic.messages.native.utils import openai_chat_refusal_text
from litellm.responses.mcp.parked_stream_dispatch import IN_FLIGHT_ROUND
from litellm.types.integrations.websearch_interception import SearchOutcome
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageToolCall,
    Delta,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    Usage,
)
from litellm.utils import CustomStreamWrapper

_MESSAGES: Final = TypeAdapter(list[AllMessageValues])
_REQUEST: Final = TypeAdapter(dict[str, object])


class _SearchOffset(TypedDict):
    websearch_tool_offset: ReadOnly[int]


class _SearchAction(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["search"] = "search"
    query: str


class _SearchResultFields(BaseModel):
    model_config = ConfigDict(frozen=True)
    search_result: str


class _CompletedSearchCall(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    type: Literal["web_search_call"] = "web_search_call"
    status: Literal["completed"] = "completed"
    action: _SearchAction
    provider_specific_fields: _SearchResultFields


class _SearchMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)
    websearch_tool_calls: tuple[ChatCompletionDeltaToolCall, ...]
    web_search_calls: tuple[_CompletedSearchCall, ...]
    websearch_native_blocks: tuple[Mapping[str, object], ...]


class SearchArguments(BaseModel, frozen=True):
    query: str
    objective: str | None = None
    search_queries: tuple[str, ...] | str | None = None


class WebSearchStream(CustomStreamWrapper):
    def __init__(
        self,
        source: CustomStreamWrapper,
        callback: WebSearchInterceptionLogger,
        request: Mapping[str, object],
    ) -> None:
        self._model_name = str(request["model"]).removeprefix("hosted_vllm/")
        super().__init__(
            completion_stream=None,
            model=self._model_name,
            logging_obj=source.logging_obj,
            custom_llm_provider=source.custom_llm_provider,
        )
        self._hidden_params = source._hidden_params
        self._source = source
        self._source.send_stream_usage = True
        self._callback = callback
        self._request = request
        self._iterator = self._iterate()
        setattr(self.logging_obj, IN_FLIGHT_ROUND, self._bill_in_flight_round)

    async def __anext__(self) -> ModelResponseStream:
        return await self._iterator.__anext__()

    async def aclose(self) -> None:
        try:
            await self._iterator.aclose()
        finally:
            await self._source.aclose()

    async def _bill_in_flight_round(self) -> None:
        import litellm

        if litellm.disable_streaming_logging is True:
            return
        if isinstance(self._source, WebSearchStream):
            await self._source._bill_in_flight_round()
            return
        if self._source.logging_obj.model_call_details.get("has_dispatched_final_stream_success"):
            return
        partial: Final = self._source.partial_response()
        if partial is not None:
            await self._source.logging_obj.dispatch_success_handlers(
                partial, cache_hit=False, start_time=None, end_time=None, prefer_async_handlers=True
            )

    async def _iterate(self) -> AsyncGenerator[ModelResponseStream, None]:
        messages: Final = _MESSAGES.validate_python(self._request.get("messages", ()))
        self._messages = cast(  # cast-ok: validated chat messages dump to JSON lists without lazy content iterators
            list[AllMessageValues], _MESSAGES.dump_python(messages, mode="json")
        )
        self._chunks = deque[ModelResponseStream]()
        self._usage: tuple[Usage, ...] = ()
        self._upstream_usage_cost: float | None = 0.0
        self._finished = False
        self._tool_offset = 0
        self._search_history: tuple[_CompletedSearchCall, ...] = ()
        self._response_id: str | None = None
        self._depth, self._limit, fingerprints = agentic_loop_settings(
            MappingProxyType(
                {
                    **self._request,
                    "max_agentic_loops": self._request.get("max_agentic_loops", self._callback.max_agentic_loops),
                }
            )
        )
        self._fingerprints: tuple[str, ...] = tuple(fingerprints)
        try:
            while not self._finished:
                async for chunk in self._round():
                    yield chunk
        finally:
            await self._source.aclose()

    def _visible(self, chunk: ModelResponseStream) -> ModelResponseStream:
        choices: Final = [
            choice.model_copy(
                update=MappingProxyType(
                    {
                        "finish_reason": None,
                        "delta": choice.delta.model_copy(update=MappingProxyType({"tool_calls": None})),
                    }
                )
            )
            for choice in chunk.choices
        ]
        return chunk.model_copy(update=MappingProxyType({"id": self._response_id, "choices": choices, "usage": None}))

    def _terminal(
        self, calls: tuple[ChatCompletionMessageToolCall, ...], reason: str | None
    ) -> Iterator[ModelResponseStream]:
        if calls:
            offset: Final[_SearchOffset] = {"websearch_tool_offset": self._tool_offset}
            yield ModelResponseStream(
                id=self._response_id,
                model=self._model_name,
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(
                            tool_calls=tuple(
                                ChatCompletionDeltaToolCall(
                                    index=index,
                                    id=call.id,
                                    type=call.type,
                                    function=call.function,
                                )
                                for index, call in enumerate(calls)
                            ),
                            provider_specific_fields=offset,
                        ),
                        finish_reason=None,
                    )
                ],
            )
        yield ModelResponseStream(
            id=self._response_id,
            model=self._model_name,
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(),
                    finish_reason=reason,
                )
            ],
        )
        if self.send_stream_usage:
            usage_chunk: Final = ModelResponseStream(
                id=self._response_id,
                model=self._model_name,
                choices=[],
                usage=BaseTokenUsageProcessor.combine_usage_objects(list(self._usage)),
            )
            set_hidden_param(usage_chunk, UPSTREAM_USAGE_COST, self._upstream_usage_cost)
            bill: Final = finite_cost(getattr(usage_chunk.usage, "cost", None))
            if bill is not None:
                stamp_litellm_bill_on_usage(usage_chunk, usage_chunk.usage, bill)
            yield usage_chunk
        self._finished = True

    def _capped_followup_params(self) -> Mapping[str, object]:
        raw_extra_body: Final = self._request.get("extra_body")
        extra_body: Final[Mapping[str, object]] = (
            _REQUEST.validate_python(raw_extra_body) if isinstance(raw_extra_body, Mapping) else {}
        )
        tool_params: Final = self._callback.final_chat_followup_tool_params(
            extra_body.get("tools", self._request.get("tools")),
            extra_body.get("tool_choice", self._request.get("tool_choice")),
        )
        return {
            **tool_params,
            "extra_body": {key: value for key, value in extra_body.items() if key not in tool_params},
        }

    async def _round(self) -> AsyncGenerator[ModelResponseStream, None]:
        from litellm import acompletion
        from litellm.main import stream_chunk_builder

        self._chunks.clear()
        async for chunk in self._source:
            self._response_id = self._response_id or chunk.id
            self._chunks.append(chunk)
            if any(
                choice.delta.content
                or getattr(choice.delta, "reasoning_content", None)
                or openai_chat_refusal_text(choice.delta)
                for choice in chunk.choices
            ):
                yield self._visible(chunk)
        complete: Final = stream_chunk_builder(list(self._chunks))
        if not isinstance(complete, ModelResponse):
            raise TypeError("Search stream ended without a response")
        if len(complete.choices) != 1:
            raise ValueError("Streaming search requires exactly one completion choice")
        choice: Final = complete.choices[0]
        usage: Final = getattr(complete, "usage", None)
        if isinstance(usage, Usage):
            self._usage = (*self._usage, usage)
        upstream_usage_cost: Final = billed_usage_cost(complete, self.custom_llm_provider)
        self._upstream_usage_cost = (
            self._upstream_usage_cost + upstream_usage_cost
            if self._upstream_usage_cost is not None and upstream_usage_cost is not None
            else None
        )
        calls: Final = tuple(
            call for call in (choice.message.tool_calls or ()) if isinstance(call, ChatCompletionMessageToolCall)
        )
        searches: Final = tuple(call for call in calls if call.function.name == LITELLM_WEB_SEARCH_TOOL_NAME)
        pending: Final = tuple(call for call in calls if call.function.name != LITELLM_WEB_SEARCH_TOOL_NAME)
        capped: Final = self._depth == self._limit
        stop_searching: Final = self._depth > self._limit or (capped and bool(pending))
        if not searches or stop_searching or choice.finish_reason in ("length", "content_filter"):
            reason: Final = (
                "stop"
                if stop_searching and searches and not pending and choice.finish_reason == "tool_calls"
                else choice.finish_reason
            )
            for terminal in self._terminal(pending, reason):
                yield terminal
            return
        fingerprint: Final = check_agentic_loop_safety(
            tool_calls=[call.function.model_dump() for call in searches],
            fingerprints=() if capped else self._fingerprints,
            depth=self._depth,
            max_loops=self._limit,
            model=self._model_name,
            answered_at_cap=capped,
        )
        arguments: Final = (
            () if capped else tuple(SearchArguments.model_validate_json(call.function.arguments) for call in searches)
        )
        results: Final = await asyncio.gather(
            *(
                self._callback._execute_search(  # pyright: ignore[reportPrivateUsage]  # shared search contract
                    argument.query,
                    kwargs=MappingProxyType(self._request),
                    rich=self._callback._rich_search_input(  # pyright: ignore[reportPrivateUsage]  # shared handler
                        argument.model_dump(exclude_none=True)
                    ),
                )
                for argument in arguments
            ),
            return_exceptions=True,
        )
        outcomes: Final = (
            (SEARCH_LIMIT_REACHED,) * len(searches)
            if capped
            else tuple(WebSearchTransformation.search_outcome(result) for result in results)
        )
        outcome_texts: Final = tuple(WebSearchTransformation.search_outcome_text(outcome) for outcome in outcomes)
        self._messages = cast(  # cast-ok: this list adapter dumps JSON messages as a concrete list
            list[AllMessageValues],
            _MESSAGES.dump_python(
                (
                    *self._messages,
                    choice.message.model_dump(exclude_none=True),
                    *(
                        _REQUEST.validate_python(
                            MappingProxyType(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.id,
                                    "content": text,
                                }
                            )
                        )
                        for call, text in zip(searches, outcome_texts, strict=True)
                    ),
                ),
                mode="json",
            ),
        )
        if not capped:
            yield self._search_results_chunk(searches, arguments, outcomes, outcome_texts)
        if pending:
            for terminal in self._terminal(pending, "tool_calls"):
                yield terminal
            return
        tool_params: Final[Mapping[str, object]] = self._capped_followup_params() if capped else MappingProxyType({})
        followup: Final = with_agentic_loop_metadata(
            build_agentic_followup_kwargs(
                request_kwargs=filter_followup_kwargs(_REQUEST.validate_python(self._request)),
                patch_kwargs=tool_params,
                request_params=frozenset(("model", "messages", "stream", "tool_choice")),
                depth=self._depth,
                max_loops=self._limit,
                fingerprints=self._fingerprints,
                fingerprint=fingerprint,
            )
        )
        complete_stream: Final = (
            cast(  # cast-ok: follow-up kwargs forward the completion API's validated dynamic options
                Callable[..., Awaitable[object]], acompletion
            )
        )
        next_stream: Final = await complete_stream(
            model=f"hosted_vllm/{self._model_name}",
            messages=self._messages,
            stream=True,
            tool_choice=tool_params.get("tool_choice"),
            **followup,
        )
        if not isinstance(next_stream, CustomStreamWrapper):
            raise TypeError("Search follow-up did not return a stream")
        self._source = next_stream
        self._source.send_stream_usage = True
        self._depth += 1
        self._fingerprints = (*self._fingerprints, fingerprint)

    def _search_results_chunk(
        self,
        searches: Sequence[ChatCompletionMessageToolCall],
        arguments: Sequence[SearchArguments],
        outcomes: Sequence[SearchOutcome],
        outcome_texts: Sequence[str],
    ) -> ModelResponseStream:
        native_pairs: Final = tuple(
            self._callback.native_result_pair(argument.query, outcome)
            for argument, outcome in zip(arguments, outcomes, strict=True)
        )
        self._search_history = (
            *self._search_history,
            *(
                _CompletedSearchCall(
                    id=f"ws_search_{self._depth}_{call.id}",
                    action=_SearchAction(query=argument.query),
                    provider_specific_fields=_SearchResultFields(search_result=text),
                )
                for call, argument, text in zip(searches, arguments, outcome_texts, strict=True)
            ),
        )
        search_metadata: Final = _SearchMetadata(
            websearch_tool_calls=tuple(
                ChatCompletionDeltaToolCall(
                    index=self._tool_offset + index,
                    id=f"search_{self._depth}_{call.id}",
                    type=call.type,
                    function=call.function,
                )
                for index, call in enumerate(searches)
            ),
            web_search_calls=self._search_history,
            websearch_native_blocks=tuple(chain.from_iterable(native_pairs)),
        )
        chunk: Final = ModelResponseStream(
            id=self._response_id,
            model=self._model_name,
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(provider_specific_fields=search_metadata.model_dump(mode="json")),
                    finish_reason=None,
                )
            ],
        )
        self._tool_offset += len(searches)
        return chunk


def streaming_search_callback(
    request: Mapping[str, object],
    provider: str | None,
) -> WebSearchInterceptionLogger | None:
    import litellm
    from litellm.integrations.websearch_interception.tools import is_web_search_tool_chat_completion

    if provider != "hosted_vllm":
        return None
    tools: Final = request.get("tools")
    if not isinstance(tools, list) or not any(is_web_search_tool_chat_completion(tool) for tool in tools):
        return None
    return next(
        (
            callback
            for callback in litellm.callbacks
            if isinstance(callback, WebSearchInterceptionLogger) and provider in callback.enabled_providers
        ),
        None,
    )


def wrap_websearch_stream(
    response: CustomStreamWrapper,
    request: Mapping[str, object],
    provider: str | None,
) -> CustomStreamWrapper:
    if request.get("_agentic_loop_depth"):
        return response
    callback: Final = streaming_search_callback(request, provider)
    return WebSearchStream(response, callback, request) if callback is not None else response
