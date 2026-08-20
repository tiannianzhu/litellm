import functools
import json
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Final, Literal

import httpx
import prisma.errors
import pytest
from fastapi import HTTPException
from prisma._async_http import Response
from prisma.engine.utils import handle_response_errors

import litellm
from litellm.litellm_core_utils.routing_common_utils import format_fallback_outcome_message
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.proxy._types import ProxyErrorTypes, ProxyException
from litellm.proxy.common_utils.openai_error_payload import (
    client_error_message,
    error_status_code,
    litellm_call_id_headers,
    openai_error_param,
    openai_error_type,
    proxy_exception_for,
    relayed_provider_specific_fields,
    route_failure_proxy_exception,
    status_typed_proxy_exception,
    under_caller_headers,
    with_litellm_call_id,
)
from litellm.proxy.common_utils.responses_stream_errors import ResponsesStreamErrorState
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.types.router import RouterErrors, RouterRateLimitError


def test_responses_failure_keeps_sent_response_and_ignores_an_unsent_chunk() -> None:
    state: Final = ResponsesStreamErrorState()
    sent: Final = {
        "id": "resp_sent", "object": "response", "created_at": 123, "model": "sent-model",
        "output": [{"type": "message", "id": "msg_sent", "role": "assistant", "content": []}],
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        "user": "fixture-user", "metadata": {"thread": "fixture-thread"},
    }
    state.observe_chunk({"type": "response.created", "sequence_number": 7, "response": sent})
    state.mark_emitted("sent frame")
    state.observe_chunk({
        "type": "response.completed", "sequence_number": 100,
        "response": {**sent, "id": "resp_rejected", "usage": {"input_tokens": 900, "output_tokens": 0,
                                                                 "total_tokens": 900}},
    })
    frame: Final = state.format_failure(HTTPException(status_code=400, detail="safe rejection"))
    assert frame is not None
    event: Final = json.loads(frame.split("data: ", 1)[1])
    assert event["sequence_number"] == 8
    assert event["response"]["id"] == sent["id"]
    assert event["response"]["model"] == sent["model"]
    assert event["response"]["created_at"] == sent["created_at"]
    assert event["response"]["output"] == sent["output"]
    assert event["response"]["usage"] == sent["usage"]
    assert event["response"]["user"] == sent["user"]
    assert event["response"]["metadata"] == sent["metadata"]
    assert event["response"]["error"]["message"] == "safe rejection"
    assert state.format_failure(RuntimeError("second failure")) is None


def test_responses_guardrail_failure_keeps_usage_without_replaying_blocked_terminal_output() -> None:
    from litellm.exceptions import GuardrailRaisedException
    from litellm.types.llms.openai import ResponseCompletedEvent, ResponseCreatedEvent, ResponsesAPIResponse

    state: Final = ResponsesStreamErrorState("public-model")
    sent_response: Final = ResponsesAPIResponse(
        id="resp_sent", object="response", created_at=123, model="public-model", output=[], status="in_progress",
    )
    created: Final = ResponseCreatedEvent(type="response.created", sequence_number=7, response=sent_response)
    state.observe_chunk(created)
    state.mark_emitted(created.model_dump_json())
    blocked_text: Final = "content rejected by the output guardrail"
    terminal: Final = ResponseCompletedEvent(
        type="response.completed", sequence_number=100,
        response=ResponsesAPIResponse.model_validate({
            "id": "resp_backend", "object": "response", "created_at": 456, "model": "backend-model",
            "status": "completed", "user": "fixture-user", "metadata": {"thread": "fixture-thread"},
            "usage": {"input_tokens": 30, "output_tokens": 5, "total_tokens": 35},
            "output": [{
                "type": "message", "id": "msg_blocked", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": blocked_text, "annotations": []}],
            }],
        }),
    )
    frame: Final = state.format_failure(
        GuardrailRaisedException(guardrail_name="fixture", message="Response blocked"),
        stream=SimpleNamespace(completed_response=terminal),
    )
    assert frame is not None
    failed: Final = json.loads(frame.split("data: ", 1)[1])
    assert blocked_text not in frame
    assert failed["response"]["output"] == sent_response.output
    assert failed["response"]["id"] == sent_response.id
    assert failed["response"]["model"] == sent_response.model
    assert failed["response"]["created_at"] == sent_response.created_at
    assert failed["response"]["usage"]["total_tokens"] == terminal.response.usage.total_tokens
    assert failed["response"]["user"] == terminal.response.user
    assert failed["response"]["metadata"] == terminal.response.metadata
    assert failed["sequence_number"] == created.sequence_number + 1


def test_message_unwrap_removes_only_litellm_wrappers_and_appended_router_diagnostics():
    import litellm
    from litellm.litellm_core_utils.routing_common_utils import format_fallback_outcome_message

    original: Final = "This model always has reasoning enabled and cannot be disabled."
    exception: Final = litellm.UnsupportedParamsError(
        message=original + format_fallback_outcome_message("fixture-group", ("fixture-fallback",), "fixture failure"),
        max_retries=3, num_retries=2, litellm_debug_info="fixture diagnostic",
    )
    assert client_error_message(exception) == original
    assert client_error_message("CustomerError: retain this prefix and JSON {\"x\": 1}") == (
        "CustomerError: retain this prefix and JSON {\"x\": 1}"
    )
    assert "fixture-group" in exception.message
    assert client_error_message("Invalid configuration:\nmodel=fixture\nChoose a supported value.") == (
        "Invalid configuration:\nmodel=fixture\nChoose a supported value."
    )


def test_mapped_context_overflow_keeps_the_client_message_and_original_provider_response() -> None:
    import litellm
    from litellm.litellm_core_utils.exception_mapping_utils import exception_type

    body: Final = {
        "error": {
            "code": "context_length_exceeded",
            "message": "Your input exceeds the context window of this model.",
            "type": "invalid_request_error",
        }
    }
    response: Final = httpx.Response(
        400,
        request=httpx.Request("POST", "https://fixture.invalid/v1/chat/completions"),
        json=body,
    )
    original: Final = BaseLLMException(status_code=400, message=json.dumps(body), response=response)
    with pytest.raises(litellm.ContextWindowExceededError) as caught:
        exception_type(model="fixture-model", original_exception=original, custom_llm_provider="bedrock_mantle")

    assert client_error_message(caught.value) == "prompt is too long: your prompt exceeds the model's context window"
    assert caught.value.response is response
    assert caught.value.response.json() == body


def _raise_mapped_connect_failure() -> None:
    import litellm

    try:
        raise httpx.ConnectError(
            "Cannot connect to host internal.example:8000 ssl:<ssl.SSLContext object at 0x7f81b8e31400> "
            "[Connect call failed ('internal.example', 8000)]"
        )
    except httpx.ConnectError:
        raise litellm.InternalServerError(
            message=(
                "InternalServerError: Hosted_vllmException - Cannot connect to host internal.example:8000 "
                "ssl:<ssl.SSLContext object at 0x7f81b8e31400> [Connect call failed ('internal.example', 8000)]"
            ),
            model="fixture-model",
            llm_provider="hosted_vllm",
        )


def test_a_connection_failure_answers_with_a_stable_message():
    import litellm

    with pytest.raises(litellm.InternalServerError) as caught:
        _raise_mapped_connect_failure()
    assert client_error_message(caught.value) == "Could not reach the model service."


def test_a_timeout_answers_with_a_stable_message():
    import litellm

    with pytest.raises(litellm.Timeout) as caught:
        raise litellm.Timeout(
            message="Timeout Error: Hosted_vllmException - timed out waiting for internal.example:8000",
            model="fixture-model",
            llm_provider="hosted_vllm",
        ) from httpx.ReadTimeout("timed out waiting for internal.example:8000")
    assert client_error_message(caught.value) == "The model service timed out."


@pytest.mark.parametrize(
    "transport_error",
    (
        DBLookupDeadlineExceeded("key", 1.0),
        httpx.ReadTimeout("db.internal:5432 timed out"),
        httpx.ConnectError("Cannot connect to db.internal:5432"),
    ),
)
def test_a_classified_database_outage_preserves_its_message_over_its_transport_cause(
    transport_error: Exception,
) -> None:
    message: Final = "The authentication database is temporarily unreachable. Please retry shortly."
    try:
        raise transport_error
    except Exception as cause:
        with pytest.raises(ProxyException) as caught:
            raise ProxyException(message=message, type=ProxyErrorTypes.no_db_connection, param=None, code=503) from cause

    assert client_error_message(caught.value) == message


def test_wrapper_labels_are_stripped_from_plain_text_provider_errors():
    assert client_error_message("RateLimitError: OpenAIException - slow down") == "slow down"
    assert client_error_message("AzureException RateLimitError - slow down") == "slow down"
    assert client_error_message("Timeout Error: Hosted_vllmException - upstream busy") == "upstream busy"


def test_a_non_transport_cause_keeps_the_provider_message():
    import litellm

    with pytest.raises(litellm.InternalServerError) as caught:
        raise litellm.InternalServerError(
            message="InternalServerError: Hosted_vllmException - quota exhausted for this key",
            model="fixture-model",
            llm_provider="hosted_vllm",
        ) from ValueError("fixture bug")
    assert client_error_message(caught.value) == "quota exhausted for this key"


@pytest.mark.parametrize(
    "message_source,status_code", (("body", 400), ("response", 400), ("message", 400), ("body", 500))
)
def test_a_provider_rejection_after_a_connection_failure_keeps_its_message(
    message_source: Literal["body", "response", "message"],
    status_code: int,
) -> None:
    import litellm

    explanation: Final = "The request parameter is outside its allowed range."
    response: Final = (
        httpx.Response(
            400,
            request=httpx.Request("POST", "https://fixture.invalid/inference"),
            json={"error": {"message": explanation}},
        )
        if message_source == "response"
        else None
    )
    error_class: Final = litellm.BadRequestError if status_code == 400 else litellm.InternalServerError
    try:
        raise httpx.ConnectError("previous attempt failed to connect")
    except httpx.ConnectError:
        with pytest.raises(error_class) as caught:
            raise error_class(
                message=explanation if message_source == "message" else "secondary diagnostic",
                model="fixture-model",
                llm_provider="hosted_vllm",
                response=response,
                body={"message": explanation} if message_source == "body" else None,
            )
    assert client_error_message(caught.value) == explanation


@pytest.mark.parametrize("failure", ("http_status", "provider_status", "synthesized_status"))
def test_a_real_provider_status_keeps_its_message_after_a_previous_timeout(
    failure: Literal["http_status", "provider_status", "synthesized_status"],
) -> None:
    import litellm

    explanation: Final = "The model service has no capacity available."
    request: Final = httpx.Request("POST", "https://fixture.invalid/inference")
    http_error: Final = httpx.HTTPStatusError(
        explanation, request=request, response=httpx.Response(500, request=request, text=explanation)
    )
    provider_error: Final = (
        http_error
        if failure == "http_status"
        else BaseLLMException(500, explanation, status_code_is_synthesized=failure == "synthesized_status")
    )
    try:
        raise httpx.ReadTimeout("previous attempt timed out")
    except httpx.ReadTimeout:
        try:
            if failure == "provider_status":
                raise provider_error from http_error
            raise provider_error
        except (httpx.HTTPStatusError, BaseLLMException):
            with pytest.raises(litellm.InternalServerError) as caught:
                raise litellm.InternalServerError(
                    message=f"Hosted_vllmException - {explanation}",
                    model="fixture-model",
                    llm_provider="hosted_vllm",
                )
    expected: Final = "The model service timed out." if failure == "synthesized_status" else explanation
    assert client_error_message(caught.value) == expected


@pytest.mark.parametrize(
    "transport_error,expected",
    (
        (httpx.ConnectError("Cannot connect to host internal.example:8000"), "Could not reach the model service."),
        (httpx.ReadTimeout("internal.example:8000 timed out"), "The model service timed out."),
    ),
)
def test_a_native_provider_wrapper_still_sanitizes_transport_failures(
    transport_error: httpx.TransportError, expected: str
) -> None:
    import litellm

    try:
        raise transport_error
    except httpx.TransportError as original:
        try:
            raise AnthropicError(status_code=500, message=str(original))
        except AnthropicError as wrapped:
            with pytest.raises(litellm.InternalServerError) as caught:
                raise litellm.InternalServerError(
                    message=wrapped.message, model="fixture-model", llm_provider="anthropic"
                )
    assert client_error_message(caught.value) == expected


@pytest.mark.parametrize("cause", (None, ValueError("current non-transport failure")))
def test_an_explicit_cause_or_suppressed_context_ignores_a_previous_timeout(cause: Exception | None) -> None:
    import litellm

    explanation: Final = "quota exhausted for this key"
    try:
        raise httpx.ReadTimeout("previous attempt timed out")
    except httpx.ReadTimeout:
        with pytest.raises(litellm.InternalServerError) as caught:
            raise litellm.InternalServerError(
                message=f"Hosted_vllmException - {explanation}",
                model="fixture-model",
                llm_provider="hosted_vllm",
            ) from cause
    assert client_error_message(caught.value) == explanation


def test_a_current_connection_failure_is_not_replaced_by_a_previous_timeout() -> None:
    try:
        raise httpx.ReadTimeout("previous attempt timed out")
    except httpx.ReadTimeout:
        with pytest.raises(httpx.ConnectError) as caught:
            raise httpx.ConnectError("current attempt failed to connect")
    assert client_error_message(caught.value) == "Could not reach the model service."


@pytest.mark.timeout(10)
def test_a_deep_retry_chain_with_shared_links_resolves_without_exploding():
    import litellm

    exc: Exception = httpx.ConnectError("root transport failure")
    for _ in range(28):
        try:
            raise exc
        except Exception as caught:
            try:
                raise RuntimeError("wrap") from caught
            except RuntimeError as wrapped:
                exc = wrapped
    with pytest.raises(litellm.InternalServerError) as raised:
        raise litellm.InternalServerError(
            message="InternalServerError: Hosted_vllmException - Cannot connect to host internal.example:8000",
            model="fixture-model",
            llm_provider="hosted_vllm",
        ) from exc
    assert client_error_message(raised.value) == "Could not reach the model service."


def test_responses_context_error_preserves_terminal_response_and_usage_through_router_wrapper():
    import litellm
    from litellm.litellm_core_utils.add_retry_fallback_headers import HiddenParamsAsyncIteratorWrapper
    from litellm.types.llms.openai import ResponseAPIUsage, ResponseFailedEvent, ResponsesAPIResponse

    terminal = ResponseFailedEvent(
        type="response.failed", sequence_number=12,
        response=ResponsesAPIResponse(
            id="resp_fixture", object="response", created_at=123, model="fixture-model", output=[], status="failed",
            usage=ResponseAPIUsage(input_tokens=10, output_tokens=2, total_tokens=12),
            user="fixture-user", metadata={"thread": "fixture-thread"},
            error={"code": "context_length_exceeded", "message": "backend message"},
        ),
    )
    stream = HiddenParamsAsyncIteratorWrapper(SimpleNamespace(completed_response=terminal))
    formatter = ResponsesStreamErrorState("public-model")
    frame = formatter.format_failure(
        litellm.ContextWindowExceededError(message="safe message", model="fixture-model", llm_provider="hosted_vllm"),
        stream=stream,
    )
    event = json.loads(frame.split("data: ", 1)[1])
    assert event["type"] == "response.failed"
    assert event["sequence_number"] == 12
    assert event["response"]["id"] == "resp_fixture"
    assert event["response"]["created_at"] == 123
    assert event["response"]["user"] == "fixture-user"
    assert event["response"]["metadata"] == {"thread": "fixture-thread"}
    assert event["response"]["usage"]["total_tokens"] == 12
    assert event["response"]["error"]["code"] == "context_length_exceeded"
    assert "safe message" in event["response"]["error"]["message"]
    assert terminal.response.error["message"] == "backend message"


@pytest.mark.parametrize(
    ("provider_code", "private_value"),
    [
        ("backend_error http://provider.internal:9000/v1", "provider.internal"),
        ('{"code":"backend_error","privateKey":"opaque-fixture-value-123"}', "opaque-fixture-value-123"),
    ],
    ids=("hostname", "json-credential"),
)
def test_responses_stream_redacts_internal_details_in_a_carried_provider_code(
    provider_code: str, private_value: str
) -> None:
    from litellm.constants import PROVIDER_ERROR_BODY_ATTRIBUTE

    error: Final = ProxyException("request rejected", "invalid_request_error", None, code=400)
    setattr(error, PROVIDER_ERROR_BODY_ATTRIBUTE, {"code": provider_code})

    frame: Final = ResponsesStreamErrorState("public-model").format_failure(error)

    assert frame is not None
    relay: Final = json.loads(frame.split("data: ", 1)[1])["response"]["error"]
    assert "backend_error" in relay["code"]
    assert private_value not in frame


@pytest.mark.parametrize("code", [400, "400", "invalid_request_error", "rate_limit_exceeded", "context_length_exceeded"])
def test_responses_context_error_requires_typed_or_explicit_overflow(code):
    error = ProxyException(message="context_length_exceeded text alone is not enough", type="invalid_request_error",
                           param=None, code=400, openai_code=code)
    frame = ResponsesStreamErrorState("fixture").format_failure(error)
    assert frame is not None
    event = json.loads(frame.split("data: ", 1)[1])
    assert (event["response"]["error"]["code"] == "context_length_exceeded") is (code == "context_length_exceeded")


@pytest.mark.parametrize(
    "status_code, expected_type",
    [
        (400, "invalid_request_error"),
        (401, "authentication_error"),
        (403, "permission_error"),
        (404, "invalid_request_error"),
        (408, "invalid_request_error"),
        (422, "invalid_request_error"),
        (429, "rate_limit_error"),
        (499, "invalid_request_error"),
        (500, "internal_server_error"),
        (502, "internal_server_error"),
        (503, "internal_server_error"),
    ],
)
def test_status_code_decides_the_type_when_the_exception_carries_none(status_code: int, expected_type: str):
    """A route that raises a bare HTTPException carries no error type, so the status it
    answered with is the only thing left to name the OpenAI type from."""
    assert openai_error_type(HTTPException(status_code=status_code, detail="boom"), status_code) == expected_type


def test_a_carried_type_wins_over_the_one_the_status_would_imply():
    """A ProxyException raised mid-request already names its own type, and relabelling a
    402 budget_exceeded as the status map's guess would lose what the client branches on."""
    carried = ProxyException(
        message="Budget has been exceeded",
        type=ProxyErrorTypes.budget_exceeded.value,
        param=None,
        code=400,
    )

    assert openai_error_type(carried, 400) == ProxyErrorTypes.budget_exceeded.value


@pytest.mark.parametrize("carried_type", [None, 400, {"type": "invalid_request_error"}, ["invalid_request_error"]])
def test_a_non_string_carried_type_falls_back_to_the_status(carried_type: object):
    """OpenAI types error.type as a string, so anything else on the exception is not one and
    must not reach the wire the way the literal "None" used to."""

    class _Carrier(Exception):
        type = carried_type

    assert openai_error_type(_Carrier("boom"), 401) == "authentication_error"


def test_the_type_is_never_the_string_none_after_a_json_round_trip():
    """The bug this module exists for: json.dumps of a "None" default is indistinguishable
    from a real type to a client's error handler."""
    payload = json.loads(
        json.dumps(
            {
                "type": openai_error_type(HTTPException(status_code=400, detail="boom"), 400),
                "param": openai_error_param(HTTPException(status_code=400, detail="boom")),
            }
        )
    )

    assert payload == {"type": "invalid_request_error", "param": None}


def test_a_carried_param_names_the_offending_field():
    carried = ProxyException(message="Invalid purpose", type="invalid_request_error", param="purpose", code=400)

    assert openai_error_param(carried) == "purpose"


@pytest.mark.parametrize("exc", [HTTPException(status_code=400, detail="boom"), ValueError("boom"), None])
def test_param_is_json_null_when_the_exception_names_no_field(exc: Exception | None):
    assert openai_error_param(exc) is None


def test_a_non_string_carried_param_is_json_null():
    class _Carrier(Exception):
        param = 42

    assert openai_error_param(_Carrier("boom")) is None


def test_a_carried_status_code_wins_over_the_default():
    assert error_status_code(HTTPException(status_code=429, detail="slow down"), 400) == 429


@pytest.mark.parametrize("default", [400, 500])
def test_the_default_status_stands_when_the_exception_carries_none(default: int):
    assert error_status_code(ValueError("boom"), default) == default


@pytest.mark.parametrize(
    "carried_status",
    [True, False, "slow down", "", None, 429.0, 200, 1301, 0, "200", "1301", "0", "0429", " 429", "\u0664\u0662\u0669", "4" * 5000],
)
def test_a_carried_status_that_is_not_an_error_status_falls_back_to_the_default(carried_status: object):
    """True is an int in Python but not an HTTP status, and answering a 200 or a 1301 either reads
    as success or makes uvicorn drop the connection."""

    class _Carrier(Exception):
        status_code = carried_status

    assert error_status_code(_Carrier("boom"), 500) == 500


def test_a_status_carried_as_a_decimal_string_is_answered_as_that_status():
    """Provider stream-error chunks pass the vendor's code through as a string ``status_code``,
    and the shared handler used to answer it as is, so dropping it turned a rate limit into a 500."""

    class _Carrier(Exception):
        status_code = "429"

    assert error_status_code(_Carrier("slow down"), 500) == 429
    assert proxy_exception_for(_Carrier("slow down"), default_status_code=500).to_dict() == {
        "message": "slow down",
        "type": "rate_limit_error",
        "param": None,
        "code": "429",
    }


def test_a_proxy_exception_keeps_the_status_it_was_raised_with():
    """ProxyException stores its status as the string ``code`` rather than ``status_code``,
    so a route tail that rewraps one used to answer a 4xx rejection as a 500."""
    rejection = ProxyException(message="session_id is required", type="bad_request_error", param="session_id", code=400)

    assert error_status_code(rejection, 500) == 400


@pytest.mark.parametrize("carried_code", [None, "None", "", "rate_limited", "4xx", 404, "200", "1301"])
def test_a_code_that_is_not_a_stringified_error_status_falls_back_to_the_default(carried_code: object):
    """Only ProxyException's stringified status is a status; ``code`` on anything else
    (OpenAI's ``invalid_api_key``, a stray int) says nothing about the HTTP answer."""

    class _Carrier(Exception):
        code = carried_code

    assert error_status_code(_Carrier("boom"), 500) == 500


def test_a_status_code_wins_over_a_stringified_code():
    class _Carrier(Exception):
        status_code = 429
        code = "400"

    assert error_status_code(_Carrier("boom"), 500) == 429


def test_a_status_carried_by_an_exception_drives_the_type_it_reports():
    """The two helpers compose at every call site: the status the exception carries is what
    names its type, not the default the route would have used."""
    exc = HTTPException(status_code=403, detail="blocked by policy")

    assert openai_error_type(exc, error_status_code(exc, 400)) == "permission_error"


def test_an_upstream_5xx_body_does_not_relabel_the_internal_server_error():
    from litellm.exceptions import InternalServerError

    carried = InternalServerError(
        message="Controlled provider failure",
        model="gpt-5.4-mini",
        llm_provider="openai",
        body={"message": "Controlled provider failure", "type": "server_error", "code": "500"},
    )

    assert carried.body == {"message": "Controlled provider failure", "type": "server_error", "code": "500"}
    assert openai_error_type(carried, error_status_code(carried, 400)) == "internal_server_error"


def test_a_stringified_none_type_or_param_is_treated_as_absent():
    from litellm.exceptions import BadRequestError

    carried = BadRequestError(
        message="Content blocked",
        model="claude-haiku-4-5",
        llm_provider="litellm_proxy",
        body={"message": "Content blocked", "type": "None", "param": "None", "code": "400"},
    )

    assert carried.type == "None"
    assert openai_error_type(carried, 400) == "invalid_request_error"
    assert openai_error_param(carried) is None


def test_a_failed_request_answers_with_the_call_id_it_was_logged_under():
    assert litellm_call_id_headers("call-7836") == {"x-litellm-call-id": "call-7836"}
    assert litellm_call_id_headers(None) is None


def test_an_already_shaped_proxy_error_answers_with_the_call_id_it_was_logged_under():
    raised_without_id = ProxyException(message="budget exceeded", type="budget_exceeded", param="key", code=402)

    carried = with_litellm_call_id(raised_without_id, "call-7836")

    assert carried is raised_without_id
    assert carried.headers == {"x-litellm-call-id": "call-7836"}
    assert (carried.message, carried.type, carried.param, carried.code) == (
        "budget exceeded",
        "budget_exceeded",
        "key",
        "402",
    )


def test_a_proxy_error_keeps_the_call_id_it_was_raised_with():
    raised_with_id = ProxyException(
        message="nope", type="None", param=None, code=400, headers={"x-litellm-call-id": "first"}
    )

    assert with_litellm_call_id(raised_with_id, "second").headers == {"x-litellm-call-id": "first"}
    assert with_litellm_call_id(ProxyException(message="nope", type="None", param=None, code=400), None).headers == {}


def test_a_proxy_error_raised_with_a_differently_cased_call_id_still_answers_the_logged_one() -> None:
    raised: Final = ProxyException(
        message="nope", type="None", param=None, code=400, headers={"X-Litellm-Call-Id": "hook-call-id"}
    )

    assert with_litellm_call_id(raised, "logged-call-id").headers.get("x-litellm-call-id") == "logged-call-id"


def test_a_callers_header_replaces_a_raised_one_whose_name_differs_only_in_case() -> None:
    assert under_caller_headers({"retry-after": "9", "X-Trace": "raised"}, {"Retry-After": "3"}) == {
        "X-Trace": "raised",
        "Retry-After": "3",
    }


@pytest.mark.parametrize(
    "raised_status, expected_type",
    [
        (400, "invalid_request_error"),
        (404, "invalid_request_error"),
        (401, "auth_error"),
        (403, "auth_error"),
        (422, "invalid_request_error"),
        (500, "internal_server_error"),
    ],
)
def test_a_catch_all_handler_keeps_the_status_its_route_answered_with(raised_status: int, expected_type: str) -> None:
    wrapped: Final = proxy_exception_for(
        HTTPException(status_code=raised_status, detail={"message": "boom"}),
        default_status_code=400,
    )

    assert (wrapped.code, wrapped.type) == (str(raised_status), expected_type)


@pytest.mark.parametrize(
    "default_status_code, expected_type", [(400, "invalid_request_error"), (500, "internal_server_error")]
)
def test_an_exception_carrying_no_status_falls_back_to_the_routes_default(default_status_code: int, expected_type: str) -> None:
    wrapped: Final = proxy_exception_for(ValueError("boom"), default_status_code=default_status_code)

    assert (wrapped.code, wrapped.type) == (str(default_status_code), expected_type)


def test_a_proxy_exception_passes_through_with_the_type_it_already_named() -> None:
    raised: Final = ProxyException(
        message="Budget has been exceeded",
        type=ProxyErrorTypes.budget_exceeded.value,
        param="max_budget",
        code=400,
    )

    assert proxy_exception_for(raised, default_status_code=500) is raised


def test_the_message_is_what_the_route_raised_without_an_invented_prefix() -> None:
    assert proxy_exception_for(ValueError("boom"), default_status_code=400).message == "boom"


def test_an_http_exceptions_detail_survives_the_wrapping() -> None:
    wrapped: Final = proxy_exception_for(
        HTTPException(status_code=400, detail={"error": "Invalid budget_duration 'not-a-duration'."}),
        default_status_code=400,
    )

    assert "Invalid budget_duration" in wrapped.message


@pytest.mark.parametrize(
    "wrap",
    [
        status_typed_proxy_exception,
        functools.partial(proxy_exception_for, default_status_code=500),
        functools.partial(route_failure_proxy_exception, message="busy, retry later", default_status_code=500),
    ],
)
def test_an_http_exceptions_safe_headers_survive_the_wrapping_without_touching_the_raised_ones(
    wrap: Callable[[HTTPException], ProxyException],
) -> None:
    raised_headers: Final = {
        "Retry-After": "3",
        "Content-Length": "1",
        "Access-Control-Allow-Origin": "*",
        "Authorization": "<GUARDRAIL_CREDENTIAL>",
        "X-Busy-Reason": "queue full \u2192 retry",
        "X-Split": "1\r\nSet-Cookie: session=stolen",
        "X Spaced": "1",
        "X-Retry-At": "Wed, 21 Oct 2026 07:28:00 GMT",
        "X-Busy-Note": "caf\xe9\tfull",
        "X-Padded": " 3",
        "X-Trailing-Tab": "3\t",
    }
    raised: Final = HTTPException(status_code=429, detail="busy, retry later", headers=dict(raised_headers))

    answered: Final = with_litellm_call_id(wrap(raised), "call-1")

    assert answered.headers == {
        "Retry-After": "3",
        "X-Retry-At": "Wed, 21 Oct 2026 07:28:00 GMT",
        "X-Busy-Note": "caf\xe9\tfull",
        "X-Padded": "3",
        "X-Trailing-Tab": "3",
        "x-litellm-call-id": "call-1",
    }, answered.headers
    assert raised.headers == raised_headers, raised.headers


def test_a_header_the_route_sets_replaces_a_raised_one_spelled_in_another_case() -> None:
    raised: Final = HTTPException(
        status_code=429, detail="busy", headers={"Retry-After": "3", "X-Litellm-Call-Id": "raised"}
    )

    answered: Final = route_failure_proxy_exception(
        raised, message="busy", default_status_code=500, headers={"x-litellm-call-id": "call-1"}
    )

    assert answered.headers == {"Retry-After": "3", "x-litellm-call-id": "call-1"}


def test_a_carried_type_survives_the_wrapping() -> None:
    class _Carrier(Exception):
        type: str = "context_window_exceeded"
        status_code: int = 400

    assert proxy_exception_for(_Carrier("boom"), default_status_code=500).type == "context_window_exceeded"


def test_a_context_window_overflow_keeps_its_overflow_code_when_a_stream_wraps_it() -> None:
    overflow: Final = litellm.ContextWindowExceededError(
        message="prompt is too long: 1350057 tokens > 1000000 maximum", model="claude", llm_provider="anthropic"
    )

    answered: Final = route_failure_proxy_exception(overflow, message=overflow.message, default_status_code=500)

    assert (answered.code, answered.to_dict()["code"]) == ("400", "context_length_exceeded")


@pytest.mark.parametrize("exc", [HTTPException(status_code=404, detail="nope"), ValueError("boom")])
def test_the_wrapped_error_serializes_as_an_openai_error_object(exc: Exception) -> None:
    body: Final = json.loads(json.dumps({"error": proxy_exception_for(exc, default_status_code=400).to_dict()}))

    assert body["error"]["param"] is None
    assert body["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize(
    "provider_failure, expected",
    [
        (
            litellm.AuthenticationError(message="invalid x-api-key", llm_provider="anthropic", model="claude-haiku-5-5"),
            ("401", "authentication_error"),
        ),
        (
            litellm.PermissionDeniedError(
                message="model not allowed",
                llm_provider="anthropic",
                model="claude-haiku-5-5",
                response=httpx.Response(403, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")),
            ),
            ("403", "permission_error"),
        ),
    ],
)
def test_a_provider_credential_failure_is_labelled_the_way_chat_completions_labels_it(
    provider_failure: Exception, expected: tuple[str, str]
) -> None:
    wrapped: Final = proxy_exception_for(provider_failure, default_status_code=400)

    assert (wrapped.code, wrapped.type) == expected


@pytest.mark.parametrize("status_code", [401, 403])
def test_a_rejection_the_route_raised_keeps_the_auth_label(status_code: int) -> None:
    wrapped: Final = proxy_exception_for(HTTPException(status_code=status_code, detail="no"), default_status_code=400)

    assert (wrapped.code, wrapped.type) == (str(status_code), "auth_error")


def test_an_exception_without_a_message_is_named_by_its_type() -> None:
    wrapped: Final = proxy_exception_for(TimeoutError(), default_status_code=500)

    assert wrapped.message == "TimeoutError"


def test_a_database_outage_answers_503_so_callers_retry_instead_of_fixing_their_request() -> None:
    wrapped: Final = proxy_exception_for(
        prisma.errors.PrismaError("Can't reach database server at `db:5432`"), default_status_code=400
    )

    assert (wrapped.code, wrapped.type) == ("503", "no_db_connection")


@pytest.mark.parametrize(
    "postgres_refusal",
    [
        'FATAL: database "litellm" is not currently accepting connections',
        "FATAL: the database system is starting up",
        "FATAL: the database system is shutting down",
        "FATAL: the database system is in recovery mode",
        "FATAL: the database system is not yet accepting connections",
        "FATAL: terminating connection due to administrator command",
        "ERROR: cannot execute UPDATE in a read-only transaction",
    ],
)
def test_a_database_refusing_work_during_a_failover_answers_503(postgres_refusal: str) -> None:
    refused: Final = prisma.errors.DataError(
        {"user_facing_error": {"message": f"Error in connector: Error querying the database: {postgres_refusal}"}}
    )

    wrapped: Final = proxy_exception_for(refused, default_status_code=400)

    assert (wrapped.code, wrapped.type) == ("503", "no_db_connection")


@pytest.mark.parametrize(
    "localized_refusal",
    [
        {
            "error_code": "P2010",
            "message": "Raw query failed. Message: `FEHLER: kann UPDATE nicht in einer Nur-Lese-Transaktion ausführen`",
            "meta": {"code": "25006"},
        },
        {
            "message": 'PostgresError { code: "57P01", message: "Verbindung wird abgebrochen", severity: "FATAL" }',
        },
    ],
)
def test_a_failover_refusal_in_a_localized_postgres_answers_503(localized_refusal: dict[str, object]) -> None:
    refused: Final = prisma.errors.DataError({"user_facing_error": localized_refusal})

    wrapped: Final = proxy_exception_for(refused, default_status_code=400)

    assert (wrapped.code, wrapped.type) == ("503", "no_db_connection")


def test_a_failover_phrase_outside_the_database_is_not_reported_as_a_database_outage() -> None:
    callback_down: Final = ValueError("FATAL: the database system is starting up")

    wrapped: Final = proxy_exception_for(callback_down, default_status_code=400)

    assert (wrapped.code, wrapped.type) == ("400", "invalid_request_error")


def test_a_database_dropped_mid_query_answers_503_though_prisma_fails_to_name_the_error() -> None:
    engine_reply_with_null_meta: Final = [{"user_facing_error": {"error_code": "P1001", "message": "", "meta": None}}]
    with pytest.raises(AttributeError) as raised:
        handle_response_errors(Response(httpx.Response(500)), engine_reply_with_null_meta)

    wrapped: Final = proxy_exception_for(raised.value, default_status_code=500)

    assert (wrapped.code, wrapped.type) == ("503", "no_db_connection")


def test_a_network_failure_outside_the_database_is_not_reported_as_a_database_outage() -> None:
    callback_unreachable: Final = httpx.ConnectError("[Errno 111] Connection refused")

    wrapped: Final = proxy_exception_for(callback_unreachable, default_status_code=500)

    assert (wrapped.code, wrapped.type) == ("500", "internal_server_error")


def _add_member_failing_with(db_error: Exception) -> None:
    try:
        raise db_error
    except Exception as e:
        raise ValueError(f"Error adding member to organization: {e}")


@pytest.mark.parametrize(
    "underlying_error, expected",
    [
        (prisma.errors.PrismaError("Can't reach database server at `db:5432`"), ("503", "no_db_connection")),
        (httpx.ConnectError("[Errno 111] Connection refused"), ("500", "internal_server_error")),
    ],
)
def test_a_route_that_rewraps_its_error_keeps_the_database_outage_it_wrapped(
    underlying_error: Exception, expected: tuple[str, str]
) -> None:
    with pytest.raises(ValueError, match="Error adding member") as raised:
        _add_member_failing_with(underlying_error)

    wrapped: Final = proxy_exception_for(raised.value, default_status_code=500)

    assert (wrapped.code, wrapped.type) == expected


def test_a_proxy_without_prisma_installed_still_answers_with_an_error_object(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "prisma", None)

    wrapped: Final = proxy_exception_for(httpx.ConnectError("[Errno 111] Connection refused"), default_status_code=500)

    assert (wrapped.code, wrapped.type) == ("500", "internal_server_error")


def _look_up_team_failing_with(lookup_error: Exception) -> None:
    try:
        raise lookup_error
    except Exception:
        raise HTTPException(status_code=404, detail="Team doesn't exist in db")


@pytest.mark.parametrize(
    "lookup_error, expected",
    [
        (DBLookupDeadlineExceeded("team", 10.0), ("503", "no_db_connection")),
        (prisma.errors.PrismaError("Can't reach database server at `db:5432`"), ("503", "no_db_connection")),
        (KeyError("team_id"), ("404", "invalid_request_error")),
    ],
)
def test_a_not_found_answer_raised_while_the_database_was_down_reports_the_outage(
    lookup_error: Exception, expected: tuple[str, str]
) -> None:
    with pytest.raises(HTTPException) as raised:
        _look_up_team_failing_with(lookup_error)

    wrapped: Final = proxy_exception_for(raised.value, default_status_code=400)

    assert (wrapped.code, wrapped.type) == expected


def test_a_lookup_that_missed_its_deadline_answers_503() -> None:
    wrapped: Final = proxy_exception_for(DBLookupDeadlineExceeded("team", 10.0), default_status_code=400)

    assert (wrapped.code, wrapped.type) == ("503", "no_db_connection")


def test_a_database_outage_answer_does_not_reveal_where_the_database_lives() -> None:
    wrapped: Final = proxy_exception_for(
        prisma.errors.PrismaError("Can't reach database server at `prod-db.internal:5432`"), default_status_code=400
    )

    assert wrapped.code == "503"
    assert "prod-db.internal" not in wrapped.message


def test_an_upstream_failure_answers_with_its_own_status_not_the_routes_default() -> None:
    upstream_overloaded: Final = litellm.ServiceUnavailableError(
        message="upstream overloaded", llm_provider="openai", model="gpt-5.4-mini"
    )

    wrapped: Final = proxy_exception_for(upstream_overloaded, default_status_code=400)

    assert (wrapped.code, wrapped.type) == ("503", "internal_server_error")


@pytest.mark.parametrize(
    "router_rejection, expected",
    [
        (f"{RouterErrors.no_deployments_with_tag_routing.value}. Passed model=gpt-5.4-mini", ("401", "auth_error")),
        (f"{RouterErrors.no_deployments_available.value}. Passed model=gpt-5.4-mini", ("429", "rate_limit_error")),
    ],
)
def test_a_router_rejection_is_labelled_by_the_status_it_answers_with(
    router_rejection: str, expected: tuple[str, str]
) -> None:
    wrapped: Final = proxy_exception_for(ValueError(router_rejection), default_status_code=400)

    assert (wrapped.code, wrapped.type) == expected


def test_ordered_failover_diagnostics_do_not_override_the_upstream_status() -> None:
    first: Final = "No deployments available for the first upstream"
    terminal: Final = "Invalid request at the second upstream"
    upstream: Final = litellm.BadRequestError(message=terminal, llm_provider="openai", model="gpt-5.4-mini")
    message: Final = (
        f"{first}\n\nLiteLLM: model group 'ordered' failed with the error above. "
        f"Deployment at order 2 in model group 'ordered' also failed: {terminal}"
    )

    wrapped: Final = route_failure_proxy_exception(upstream, message, default_status_code=500)

    assert (wrapped.code, wrapped.type, wrapped.message) == ("400", "invalid_request_error", message)


_COOLED_BACKUP: Final = str(
    RouterRateLimitError(model="backup", cooldown_time=5, enable_pre_call_checks=False, cooldown_list=["backup-1"])
)
_BACKUP_ORDER_FAILOVER: Final = (
    f"{_COOLED_BACKUP}\n\nLiteLLM: model group 'backup' failed with the error above. "
    "Deployment at order 2 in model group 'backup' also failed: Invalid request at the backup upstream"
)
_BACKUP_OVER_TPM: Final = str(
    litellm.RateLimitError(
        message=f"{RouterErrors.no_deployments_available.value}. Passed model=backup. Deployments={{}}",
        llm_provider="",
        model="backup",
    )
)
_BACKUP_UPSTREAM_SAYS_NO_DEPLOYMENT: Final = str(
    litellm.BadRequestError(
        message="OpenAIException - No deployments available for the first upstream", llm_provider="openai", model="m"
    )
)


@pytest.mark.parametrize(
    ("primary", "fallback_failure", "expected_status"),
    [
        (
            litellm.InternalServerError(message="primary failed", llm_provider="openai", model="m"),
            _COOLED_BACKUP,
            "429",
        ),
        (litellm.BadRequestError(message="primary rejected", llm_provider="openai", model="m"), _COOLED_BACKUP, "429"),
        (
            litellm.InternalServerError(message="primary failed", llm_provider="openai", model="m"),
            _BACKUP_ORDER_FAILOVER,
            "500",
        ),
        (
            litellm.InternalServerError(message="primary failed", llm_provider="openai", model="m"),
            _BACKUP_OVER_TPM,
            "429",
        ),
        (
            litellm.InternalServerError(message="primary failed", llm_provider="openai", model="m"),
            _BACKUP_UPSTREAM_SAYS_NO_DEPLOYMENT,
            "500",
        ),
    ],
    ids=[
        "primary-500-backup-cooled",
        "primary-400-backup-cooled",
        "backup-reached-a-deployment",
        "backup-over-tpm",
        "backup-upstream-text-names-no-deployment",
    ],
)
def test_a_fallback_group_with_no_deployment_left_answers_429(
    primary: litellm.InternalServerError | litellm.BadRequestError, fallback_failure: str, expected_status: str
) -> None:
    message: Final = f"{primary.message}{format_fallback_outcome_message('primary', ['backup'], fallback_failure)}"

    wrapped: Final = route_failure_proxy_exception(primary, message, default_status_code=500)

    assert (wrapped.code, wrapped.message) == (expected_status, message)


@pytest.mark.parametrize(
    "leakable",
    [
        "sk-9876543210abcdef9876543210",
        "guard-scan.internal.corp",
        "/srv/secret/app/guard.py",
    ],
)
def test_openai_error_type_and_param_redact_secrets_and_internal_details(leakable: str) -> None:
    class _Carrier(Exception):
        type: str = f"BadTypeError {leakable}"
        param: str = f"bad_field {leakable}"

    carried: Final = _Carrier("boom")
    relayed_type: Final = openai_error_type(carried, 400)
    relayed_param: Final = openai_error_param(carried)

    assert relayed_type == openai_error_type(Exception("boom"), 400)
    assert relayed_param is not None
    assert leakable not in relayed_param
    assert relayed_param.startswith("bad_field ")


def test_a_type_or_param_that_redaction_empties_falls_back_to_the_status_type_and_null() -> None:
    class _Carrier(Exception):
        type: str = "Traceback (most recent call last):"
        param: str = "Traceback (most recent call last):"

    carried: Final = _Carrier("boom")

    assert openai_error_type(carried, 400) == openai_error_type(Exception("boom"), 400)
    assert openai_error_param(carried) is None


@pytest.mark.parametrize("carried_type", ["insufficient_quota", "invalid_request_error", "server_error"])
def test_openai_error_type_relays_a_snake_case_type_the_backend_sent(carried_type: str) -> None:
    class _Carrier(Exception):
        type: str = carried_type

    assert openai_error_type(_Carrier("boom"), 400) == carried_type


@pytest.mark.parametrize("carried_type", ["BadRequestError", "Bad Request", "invalid-request", "1211"])
def test_openai_error_type_answers_the_status_type_for_a_type_outside_openais_vocabulary(carried_type: str) -> None:
    class _Carrier(Exception):
        type: str = carried_type

    assert openai_error_type(_Carrier("boom"), 400) == "invalid_request_error"
    assert openai_error_type(_Carrier("boom"), 429) == "rate_limit_error"


@pytest.mark.parametrize(
    "body",
    [
        {"object": "error", "message": "rejected", "type": "BadRequestError", "param": None, "code": 400},
        {"error": "Input validation error: `max_new_tokens` must be strictly positive", "error_type": "validation"},
        {"detail": [{"loc": ["body", "max_tokens"], "msg": "must be >= 1", "type": "value_error"}]},
    ],
    ids=["vllm", "text_generation_inference", "fastapi_validation"],
)
def test_relayed_provider_specific_fields_ignore_bodies_with_nothing_beyond_openais_error_object(
    body: dict[str, object],  # mutable-ok: BadRequestError.body is a dict
) -> None:
    rejected: Final = litellm.BadRequestError(message="rejected", model="qwen", llm_provider="hosted_vllm", body=body)

    assert relayed_provider_specific_fields(rejected) is None


def test_relayed_provider_specific_fields_keep_what_an_openai_shaped_body_adds() -> None:
    rejected: Final = litellm.BadRequestError(
        message="filtered",
        model="gpt-5.4-nano",
        llm_provider="azure",
        body={
            "message": "filtered",
            "type": None,
            "param": "prompt",
            "code": "content_filter",
            "innererror": {"code": "ResponsibleAIPolicyViolation"},
        },
    )

    assert relayed_provider_specific_fields(rejected) == {
        "code": "content_filter",
        "innererror": {"code": "ResponsibleAIPolicyViolation"},
    }


@pytest.mark.parametrize("provider_code", ["previous_response_not_found", 1211])
def test_relayed_provider_specific_fields_keep_a_provider_code_that_is_not_the_http_status(
    provider_code: str | int,
) -> None:
    rejected: Final = litellm.BadRequestError(
        message="Previous response not found.",
        model="gpt-5.6",
        llm_provider="openai",
        body={
            "message": "Previous response not found.",
            "type": "invalid_request_error",
            "param": "previous_response_id",
            "code": provider_code,
        },
    )

    assert relayed_provider_specific_fields(rejected) == {"code": provider_code}


def test_relayed_provider_specific_fields_keep_the_code_of_an_error_body_without_a_message() -> None:
    rejected: Final = litellm.BadRequestError(
        message="rejected",
        model="grok-4.7",
        llm_provider="xai",
        body={"code": "invalid-argument", "error": "Maximum number of tokens max_tokens must be positive"},
    )

    assert relayed_provider_specific_fields(rejected) == {"code": "invalid-argument"}


def test_relayed_provider_specific_fields_redact_a_secret_from_carried_fields_and_body_keys() -> None:
    secret: Final = "sk-9876543210abcdef9876543210"
    rejected: Final = litellm.ContentPolicyViolationError(
        message="filtered",
        model="gpt-5.4-nano",
        llm_provider="azure",
        provider_specific_fields={"innererror": {"detail": f"blocked for key {secret}"}},
        body={"message": "filtered", "code": "content_filter", f"key {secret}": "leaked"},
    )

    relayed: Final = relayed_provider_specific_fields(rejected)

    assert relayed is not None
    assert relayed["code"] == "content_filter"
    assert secret not in json.dumps(relayed)


@pytest.mark.parametrize(
    "credential",
    [{"value": "opaque-upstream-credential"}, [{"value": "opaque-upstream-credential"}]],
    ids=["object", "list_of_objects"],
)
def test_relayed_provider_specific_fields_redact_a_structured_value_under_a_credential_key(credential: object) -> None:
    rejected: Final = litellm.BadRequestError(
        message="rejected",
        model="qwen",
        llm_provider="hosted_vllm",
        body={"message": "rejected", "client_secret": credential, "upstream": {"region": "eu"}},
    )

    relayed: Final = relayed_provider_specific_fields(rejected)

    assert relayed is not None
    assert relayed["upstream"] == {"region": "eu"}
    assert "opaque-upstream-credential" not in json.dumps(relayed)


@pytest.mark.parametrize("header", ["Cookie", "set-cookie", "Proxy-Authorization", "x_amz_security_token"])
@pytest.mark.parametrize(
    "nesting",
    [
        lambda credential: credential,
        lambda credential: {"request_headers": credential},
        lambda credential: {"sent": [credential]},
    ],
    ids=["top_level", "nested", "inside_a_list"],
)
def test_relayed_provider_specific_fields_redact_a_credential_header(
    header: str,
    nesting: Callable[[dict[str, str]], dict[str, object]],
) -> None:
    rejected: Final = litellm.BadRequestError(
        message="rejected",
        model="qwen",
        llm_provider="hosted_vllm",
        body={"message": "rejected", "region": "eu", **nesting({header: "opaque-upstream-credential"})},
    )

    relayed: Final = relayed_provider_specific_fields(rejected)

    assert relayed is not None
    assert relayed["region"] == "eu"
    assert "opaque-upstream-credential" not in json.dumps(relayed)


@pytest.mark.parametrize(
    ("redaction_enabled", "expected_region"),
    [(True, "eu"), (False, None)],
    ids=["redaction_on", "redaction_off"],
)
def test_relayed_provider_specific_fields_survive_a_body_nested_past_the_recursion_limit(
    redaction_enabled: bool,
    expected_region: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm._logging._ENABLE_SECRET_REDACTION", redaction_enabled)
    nested: Final = functools.reduce(
        lambda inner, _: {"inner": inner},
        range(50_000),
        "deep-leaf",
    )
    rejected: Final = litellm.BadRequestError(
        message="rejected",
        model="qwen",
        llm_provider="hosted_vllm",
        body={"message": "rejected", "region": "eu", "upstream": nested},
    )

    relayed: Final = relayed_provider_specific_fields(rejected)

    assert (relayed or {}).get("region") == expected_region
    assert "deep-leaf" not in json.dumps(relayed)


def test_relayed_provider_specific_fields_survive_a_zero_recursion_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm._logging.DEFAULT_MAX_RECURSE_DEPTH", 0)
    rejected: Final = litellm.BadRequestError(
        message="rejected",
        model="qwen",
        llm_provider="hosted_vllm",
        body={"message": "rejected", "trace_ref": "trace_1", "detail": {"inner": "value"}},
    )

    relayed: Final = relayed_provider_specific_fields(rejected)

    assert relayed is not None
    assert relayed["trace_ref"] == "trace_1"
    assert "value" not in json.dumps(relayed)


@pytest.mark.parametrize(
    "field",
    [
        "token_value",
        "client-secret",
        "clientsecret",
        "privateKey",
        "x-internal-token",
        "accessToken",
        "pass",
        "pwd",
        "signature",
        "session_id",
    ],
)
@pytest.mark.parametrize("nested", [False, True], ids=["top_level", "nested"])
def test_relayed_provider_specific_fields_redact_any_credential_field_name(field: str, nested: bool) -> None:
    fields: Final = {field: "opaque-upstream-credential"}
    rejected: Final = litellm.BadRequestError(
        message="rejected",
        model="qwen",
        llm_provider="hosted_vllm",
        body={"message": "rejected", **({"debug": fields} if nested else fields)},
    )

    relayed: Final = relayed_provider_specific_fields(rejected)

    assert relayed is not None
    assert "opaque-upstream-credential" not in json.dumps(relayed)


@pytest.mark.parametrize(
    "field",
    [
        "api_key_used",
        "password_max",
        "secret_type",
        "token_expires",
        "token_count",
        "subscription_key",
        "license_key",
        "connectionString",
        "accountKey",
        "sharedKey",
        "masterKey",
        "encryption_key",
    ],
)
@pytest.mark.parametrize(
    "nesting",
    [
        lambda fields: fields,
        lambda fields: {"debug": fields},
        lambda fields: {"debug": [fields]},
    ],
    ids=["top_level", "nested", "inside_a_list"],
)
def test_relayed_provider_specific_fields_redact_text_under_a_credential_name_that_also_reads_as_a_quantity_or_key(
    field: str,
    nesting: Callable[[dict[str, str]], dict[str, object]],
) -> None:
    rejected: Final = litellm.BadRequestError(
        message="rejected",
        model="qwen",
        llm_provider="hosted_vllm",
        body={"message": "rejected", "region": "eu", **nesting({field: "opaque-upstream-credential"})},
    )

    relayed: Final = relayed_provider_specific_fields(rejected)

    assert relayed is not None
    assert relayed["region"] == "eu"
    assert "opaque-upstream-credential" not in json.dumps(relayed)


@pytest.mark.parametrize(
    "quantity",
    [3, 2.5, True, None, {"prompt": 3, "completion": 4}, [3, 4]],
    ids=["int", "float", "bool", "null", "object_of_counts", "list_of_counts"],
)
@pytest.mark.parametrize("field", ["token_count", "password_max", "api_key_used", "token_usage", "session_ttl"])
def test_relayed_provider_specific_fields_keep_a_quantity_under_a_credential_sounding_name(
    field: str, quantity: object
) -> None:
    rejected: Final = litellm.BadRequestError(
        message="rejected", model="qwen", llm_provider="hosted_vllm", body={"message": "rejected", field: quantity}
    )

    assert relayed_provider_specific_fields(rejected) == {field: quantity}


@pytest.mark.parametrize(
    "field", ["max_tokens", "prompt_tokens", "request_id", "key_id", "keyword", "passed", "bypass", "cache_key"]
)
def test_relayed_provider_specific_fields_keep_a_plain_field_name(field: str) -> None:
    rejected: Final = litellm.BadRequestError(
        message="rejected", model="qwen", llm_provider="hosted_vllm", body={"message": "rejected", field: "kept"}
    )

    assert relayed_provider_specific_fields(rejected) == {field: "kept"}


def test_relayed_provider_specific_fields_redact_a_credential_inside_json_text() -> None:
    raw: Final = json.dumps({"error": "blocked", "headers": {"Cookie": "session=opaque-upstream-credential"}})
    rejected: Final = litellm.BadRequestError(
        message="rejected",
        model="m",
        llm_provider="openrouter",
        body={"message": "rejected", "code": 400, "metadata": {"raw": raw, "provider_name": "Upstream"}},
    )

    assert relayed_provider_specific_fields(rejected) == {
        "metadata": {
            "raw": json.dumps({"error": "blocked", "headers": {"Cookie": "REDACTED"}}, separators=(",", ":")),
            "provider_name": "Upstream",
        }
    }


def test_relayed_provider_specific_fields_keep_clean_json_text_byte_for_byte() -> None:
    raw: Final = '{"error": "blocked",  "detail": [1, 2]}'
    rejected: Final = litellm.BadRequestError(
        message="rejected",
        model="m",
        llm_provider="openrouter",
        body={"message": "rejected", "code": 400, "metadata": {"raw": raw}},
    )

    assert relayed_provider_specific_fields(rejected) == {"metadata": {"raw": raw}}
