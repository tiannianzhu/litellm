import asyncio
import base64
import io
import json
import time
import zipfile
from typing import Final

import httpx
import pytest

import litellm
from litellm.deploy.production.callbacks.mineru_document_interceptor import (
    DocumentInterceptionError,
    HttpMinerUDocumentParser,
    MinerUDocumentInterceptor,
    ParseFailure,
    ParseFailureKind,
    ParseSuccess,
)
from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
from litellm.types.router import RouterGeneralSettings
from litellm.types.utils import CallTypesLiteral


class RecordingParser:
    def __init__(self, markdown: str) -> None:
        self.markdown = markdown
        self.documents: list[bytes] = []

    async def parse(self, filename: str, content: bytes, media_type: str):
        self.documents.append(content)
        return ParseSuccess(markdown=self.markdown)


@pytest.mark.asyncio
async def test_document_block_is_replaced_with_mineru_markdown() -> None:
    parser = RecordingParser("# Extracted\n\nDocument text")
    interceptor = MinerUDocumentInterceptor(parser=parser)
    pdf = base64.b64encode(b"pdf-content").decode()

    result = await interceptor.async_pre_call_hook(
        user_api_key_dict=None,
        cache=None,
        data={
            "model": "glm-5.2",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Summarize this"},
                        {
                            "type": "document",
                            "title": "paper.pdf",
                            "context": "Peer-reviewed paper",
                            "cache_control": {"type": "ephemeral"},
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf,
                            },
                        },
                    ],
                }
            ],
        },
        call_type="anthropic_messages",
    )

    assert parser.documents == [b"pdf-content"]
    assert result["messages"][0]["content"] == [
        {"type": "text", "text": "Summarize this"},
        {
            "type": "text",
            "text": (
                '<document title="paper.pdf">\n'
                "<context>Peer-reviewed paper</context>\n"
                "# Extracted\n\nDocument text\n"
                "</document>"
            ),
            "cache_control": {"type": "ephemeral"},
        },
    ]


@pytest.mark.asyncio
async def test_text_document_source_does_not_require_mineru(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "mineru_document_interception", None, raising=False)
    interceptor: Final = MinerUDocumentInterceptor()

    result = await interceptor.async_pre_call_hook(
        user_api_key_dict=None,
        cache=None,
        data={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": "Already extracted",
                            },
                        }
                    ],
                }
            ]
        },
        call_type="anthropic_messages",
    )

    assert result["messages"][0]["content"] == [{"type": "text", "text": "<document>\nAlready extracted\n</document>"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "routing", ["native", "mixed", "fallback", "unconfirmed", "direct", "default-base", "team-alias", "specific"]
)
async def test_document_passthrough_requires_a_confirmed_native_route(routing: str) -> None:
    parser: Final = RecordingParser("Parsed PDF")
    native_info: Final = {"supports_pdf_input": True}
    native_params: Final = (
        {"model": "dashscope/fixture-model", "api_base": "https://fixture.invalid/apps/anthropic"}
        if routing == "default-base"
        else {"model": "anthropic/fixture-model"}
    )
    primary: Final = {
        "model_name": "openai/*" if routing == "direct" else "fixture-model",
        "litellm_params": {**native_params, "api_key": "test-key"},
        "model_info": native_info if routing != "unconfirmed" else {},
    }
    chat: Final = {
        "model_name": "fixture-model" if routing == "mixed" else "fixture-fallback",
        "litellm_params": {
            "model": "fixture-model" if routing == "specific" else "hosted_vllm/fixture-chat",
            "custom_llm_provider": "hosted_vllm",
            "api_key": "test-key",
        },
        "model_info": {"team_id": "fixture-team", "team_public_model_name": "fixture-model"}
        if routing == "team-alias"
        else {},
    }
    router: Final = litellm.Router(
        model_list=[primary, chat] if routing in ("mixed", "fallback", "team-alias", "specific") else [primary],
        model_group_alias={"fixture-alias": "fixture-model"} if routing == "team-alias" else None,
        fallbacks=[{"fixture-model": ["fixture-fallback"]}] if routing == "fallback" else [],
        router_general_settings=RouterGeneralSettings(pass_through_all_models=routing == "direct"),
        default_litellm_params=(
            {"api_base": "https://fixture.invalid/compatible-mode/v1"} if routing == "default-base" else None
        ),
    )
    interceptor: Final = MinerUDocumentInterceptor(parser=parser, router_provider=lambda: router)
    native: Final = routing == "native"
    document: Final = {
        "type": "document",
        "source": (
            {"type": "url", "url": "https://fixture.invalid/document.pdf"}
            if native
            else {"type": "base64", "media_type": "application/pdf", "data": "cGRm"}
        ),
        "citations": {"enabled": True},
    }
    request: Final[dict[str, object]] = {
        "model": {"direct": "openai/fixture-model", "team-alias": "fixture-alias"}.get(routing, "fixture-model"),
        "model_info": native_info,
        "messages": [{"role": "user", "content": [document]}],
        **({"metadata": {"user_api_key_team_id": "fixture-team"}} if routing == "team-alias" else {}),
        **({"specific_deployment": True} if routing == "specific" else {}),
    }
    result: Final = await interceptor.async_pre_call_hook(None, None, request, "anthropic_messages")
    extracted: Final = [{"role": "user", "content": [{"type": "text", "text": "<document>\nParsed PDF\n</document>"}]}]

    assert (result is request) == native
    assert result["messages"] == (request["messages"] if native else extracted)
    assert parser.documents == ([] if native else [b"pdf"])


@pytest.mark.asyncio
async def test_invalid_base64_is_rejected_without_echoing_document() -> None:
    parser = RecordingParser("unused")
    interceptor = MinerUDocumentInterceptor(parser=parser)
    invalid_data = "not-valid-base64!!"

    with pytest.raises(DocumentInterceptionError) as exc_info:
        await interceptor.async_pre_call_hook(
            user_api_key_dict=None,
            cache=None,
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": invalid_data,
                                },
                            }
                        ],
                    }
                ]
            },
            call_type="anthropic_messages",
        )

    assert exc_info.value.status_code == 400
    assert invalid_data not in str(exc_info.value)


@pytest.mark.asyncio
async def test_non_anthropic_messages_call_is_unchanged() -> None:
    parser = RecordingParser("unused")
    interceptor = MinerUDocumentInterceptor(parser=parser)
    data: dict[str, object] = {"messages": [{"role": "user", "content": "hello"}]}

    result = await interceptor.async_pre_call_hook(
        user_api_key_dict=None,
        cache=None,
        data=data,
        call_type="acompletion",
    )

    assert result is data
    assert parser.documents == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, file_data",
    [
        ("completion", "data:application/pdf;base64,cGRmLWNvbnRlbnQ="),
        ("acompletion", "cGRmLWNvbnRlbnQ="),
        ("acompletion", "data:Application/PDF;base64,cGRmLWNvbnRlbnQ="),
        ("completion", "data:application/pdf;name=paper.pdf;base64,cGRmLWNvbnRlbnQ="),
        ("acompletion", "data:Application/X-PDF;charset=binary;base64,cGRmLWNvbnRlbnQ="),
    ],
)
async def test_chat_pdf_file_is_replaced_with_parsed_text_without_changing_other_parts(
    call_type: CallTypesLiteral, file_data: str
) -> None:
    parser: Final = RecordingParser("# Extracted PDF")
    interceptor: Final = MinerUDocumentInterceptor(parser=parser, max_file_bytes=len(b"pdf-content"))
    before: Final = {"type": "text", "text": "Read the attachment"}
    after: Final = {"type": "image_url", "image_url": {"url": "https://fixture.invalid/image.png"}}
    file: Final = {"type": "file", "file": {"filename": "paper.pdf", "file_data": file_data}}
    follow_up: Final = {"role": "user", "content": "Now summarize the attachment"}
    request: Final[dict[str, object]] = {
        "model": "hosted_vllm/fixture-model",
        "messages": [{"role": "user", "content": [before, file, after]}, follow_up],
    }

    result: Final = await interceptor.async_pre_call_hook(None, None, request, call_type)

    assert result == {
        "model": "hosted_vllm/fixture-model",
        "messages": [
            {
                "role": "user",
                "content": [
                    before,
                    {"type": "text", "text": '<document title="paper.pdf">\n# Extracted PDF\n</document>'},
                    after,
                ],
            },
            follow_up,
        ],
    }
    assert request["messages"] == [{"role": "user", "content": [before, file, after]}, follow_up]
    assert parser.documents == [b"pdf-content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded, limit, status", [("invalid!", 100, 400), ("cGRm", 1, 413)])
async def test_chat_pdf_obeys_document_validation(encoded: str, limit: int, status: int) -> None:
    parser: Final = RecordingParser("unused")
    interceptor: Final = MinerUDocumentInterceptor(parser=parser, max_file_bytes=limit)
    request: Final[dict[str, object]] = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {"filename": "paper.pdf", "file_data": f"data:application/pdf;base64,{encoded}"},
                    }
                ],
            }
        ]
    }

    with pytest.raises(DocumentInterceptionError) as error:
        await interceptor.async_pre_call_hook(None, None, request, "completion")

    assert error.value.status_code == status
    assert parser.documents == []


@pytest.mark.asyncio
@pytest.mark.parametrize("media_type", ["video/mp4", "application/pdfx"])
async def test_chat_non_pdf_file_keeps_the_existing_provider_path(media_type: str) -> None:
    parser: Final = RecordingParser("unused")
    interceptor: Final = MinerUDocumentInterceptor(parser=parser)
    request: Final[dict[str, object]] = {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "file", "file": {"file_data": f"data:{media_type};base64,dmlkZW8="}}],
            }
        ]
    }

    result: Final = await interceptor.async_pre_call_hook(None, None, request, "completion")

    assert result is request
    assert parser.documents == []


@pytest.mark.asyncio
async def test_chat_pdf_keeps_a_confirmed_native_document_route() -> None:
    parser: Final = RecordingParser("unused")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "native-pdf",
                "litellm_params": {"model": "openai/fixture-native", "api_key": "synthetic-key"},
                "model_info": {"supports_pdf_input": True},
            }
        ]
    )
    interceptor: Final = MinerUDocumentInterceptor(parser=parser, router_provider=lambda: router)
    request: Final[dict[str, object]] = {
        "model": "native-pdf",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "file", "file": {"filename": "paper.pdf", "file_data": "data:application/pdf;base64,cGRm"}}
                ],
            }
        ],
    }

    result: Final = await interceptor.async_pre_call_hook(None, None, request, "completion")

    assert result is request
    assert parser.documents == []


@pytest.mark.asyncio
async def test_anthropic_call_without_documents_does_not_require_mineru_settings() -> None:
    interceptor = MinerUDocumentInterceptor()
    data: dict[str, object] = {"messages": [{"role": "user", "content": "hello"}]}

    result = await interceptor.async_pre_call_hook(
        user_api_key_dict=None,
        cache=None,
        data=data,
        call_type="anthropic_messages",
    )

    assert result is data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, status, message",
    [
        (ParseFailureKind.TIMEOUT, 504, "Document parsing timed out"),
        (ParseFailureKind.UPSTREAM_FAILURE, 502, "Document parsing service failed"),
    ],
)
async def test_parser_failure_preserves_public_error(kind: ParseFailureKind, status: int, message: str) -> None:
    class FailingParser:
        async def parse(self, filename: str, content: bytes, media_type: str) -> ParseFailure:
            return ParseFailure(kind)

    interceptor: Final = MinerUDocumentInterceptor(parser=FailingParser())
    pdf: Final = base64.b64encode(b"pdf-content").decode()

    with pytest.raises(DocumentInterceptionError) as exc_info:
        await interceptor.async_pre_call_hook(
            user_api_key_dict=None,
            cache=None,
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": pdf,
                                },
                            }
                        ],
                    }
                ]
            },
            call_type="anthropic_messages",
        )

    assert exc_info.value.status_code == status
    assert exc_info.value.public_message == message


@pytest.mark.asyncio
async def test_extracted_text_size_limit_applies_to_text_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    settings: Final = {"max_extracted_characters": 5}
    monkeypatch.setattr(litellm, "mineru_document_interception", settings, raising=False)
    interceptor: Final = MinerUDocumentInterceptor()

    with pytest.raises(DocumentInterceptionError) as exc_info:
        await interceptor.async_pre_call_hook(
            user_api_key_dict=None,
            cache=None,
            data={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "document",
                                "source": {"type": "text", "data": "too long"},
                            }
                        ],
                    }
                ]
            },
            call_type="anthropic_messages",
        )

    assert exc_info.value.status_code == 413


_TASK: Final = "/v1/tasks/task-123"
_UPLOAD: Final = f"{_TASK}/uploads/file-123"
_RESULT: Final = "/v1/files/file-123/content"


def _task_payload(task_status: str, **file_fields: object) -> dict[str, object]:
    return {
        "task_id": "task-123",
        "status": task_status,
        "files": [{"file_id": "file-123", "status": task_status, **file_fields}],
    }


def _result_zip(*members: tuple[str, bytes]) -> bytes:
    buffer: Final = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            archive.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize(("needs_upload", "prefix"), [(True, "/mineru"), (False, "/v1/mineru")])
async def test_http_parser_uses_v1_tasks_upload_and_zip_workflow(needs_upload: bool, prefix: str) -> None:
    receipt: Final = (
        _task_payload(
            "waiting-file", upload={"url": f"http://fixture.invalid{_UPLOAD}", "headers": {"X-Upload": "required"}}
        )
        if needs_upload
        else _task_payload("pending")
    )
    result_path: Final = _RESULT if needs_upload else f"{prefix}{_RESULT}"
    exchanges: Final = iter(
        (
            ("POST", "/v1/tasks", httpx.Response(202, json=receipt)),
            *((("PUT", _UPLOAD, httpx.Response(204)),) if needs_upload else ()),
            ("GET", _TASK, httpx.Response(200, json=_task_payload("pending"))),
            ("GET", _TASK, httpx.Response(200, json=_task_payload("running"))),
            (
                "GET",
                _TASK,
                httpx.Response(
                    200, json=_task_payload("completed", result_url=f"http://fixture.invalid{result_path}?download=1")
                ),
            ),
            (
                "GET",
                _RESULT,
                httpx.Response(
                    200,
                    content=_result_zip(("markdown.md", b"# Parsed"), ("structured_content.json", b"ignored")),
                ),
            ),
        )
    )

    def handler(request: httpx.Request) -> httpx.Response:
        method, path, response = next(exchanges)
        assert (request.method, request.url.path) == (method, f"{prefix}{path}")
        assert request.url.scheme == "https"
        if request.method == "POST":
            assert not request.url.params
            assert request.headers["Content-Type"] == "application/json"
            assert json.loads(request.content) == {
                "files": [{"file_name": "document.pdf", "bytes": 3}],
                "tier": "advanced",
                "ocr_mode": "ocr",
                "output_formats": ["default"],
            }
        if request.method == "PUT":
            assert request.headers["X-Upload"] == "required"
            assert request.content == b"pdf"
        if request.url.path.endswith("/content"):
            assert request.url.params == httpx.QueryParams({"download": "1"})
        return response

    parser: Final = HttpMinerUDocumentParser(
        base_url=f"https://fixture.invalid{prefix}/",
        timeout_seconds=5,
        poll_interval_seconds=0,
        tier="advanced",
        ocr_mode="ocr",
        transport=httpx.MockTransport(handler),
    )

    assert await parser.parse("document.pdf", b"pdf", "application/pdf") == ParseSuccess(markdown="# Parsed")
    assert tuple(exchanges) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot",
    [
        _task_payload("failed"),
        _task_payload("canceled"),
        _task_payload("unknown"),
        _task_payload(
            "partial", status="failed", error={"code": "parse_failed", "message": "File could not be parsed"}
        ),
        _task_payload("completed", file_id="different", result_url=_RESULT),
        _task_payload("completed"),
        {"status": "completed", "files": []},
        {
            "status": "completed",
            "files": [
                {"file_id": "file-123", "status": "completed", "result_url": _RESULT},
                {"file_id": "file-456", "status": "completed", "result_url": "/v1/files/file-456/content"},
            ],
        },
    ],
)
async def test_http_parser_rejects_unsuccessful_tasks(snapshot: dict[str, object]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json=_task_payload("pending"))
        assert request.url.path == _TASK
        return httpx.Response(200, json=snapshot)

    parser: Final = HttpMinerUDocumentParser(base_url="https://fixture.invalid", transport=httpx.MockTransport(handler))

    assert await parser.parse("document.pdf", b"pdf", "application/pdf") == ParseFailure(
        ParseFailureKind.UPSTREAM_FAILURE
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "archive",
    [
        b"Not a ZIP",
        _result_zip(("structured_content.json", b"{}")),
        _result_zip(("markdown.md", b" \n")),
        _result_zip(("markdown.md", b"\xff")),
    ],
)
async def test_http_parser_rejects_missing_or_invalid_markdown(archive: bytes) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json=_task_payload("pending"))
        if request.url.path == _RESULT:
            return httpx.Response(200, content=archive)
        assert request.url.path == _TASK
        return httpx.Response(200, json=_task_payload("completed", result_url=_RESULT))

    parser: Final = HttpMinerUDocumentParser(base_url="https://fixture.invalid", transport=httpx.MockTransport(handler))

    assert await parser.parse("document.pdf", b"pdf", "application/pdf") == ParseFailure(
        ParseFailureKind.UPSTREAM_FAILURE
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["upload", "result"])
async def test_http_parser_rejects_links_to_another_origin(phase: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            receipt: Final = (
                _task_payload("waiting-file", upload={"url": f"https://other.invalid{_UPLOAD}", "headers": {}})
                if phase == "upload"
                else _task_payload("pending")
            )
            return httpx.Response(202, json=receipt)
        assert phase == "result" and request.url.path == _TASK
        return httpx.Response(200, json=_task_payload("completed", result_url=f"https://other.invalid{_RESULT}"))

    parser: Final = HttpMinerUDocumentParser(base_url="https://fixture.invalid", transport=httpx.MockTransport(handler))

    assert await parser.parse("document.pdf", b"pdf", "application/pdf") == ParseFailure(
        ParseFailureKind.UPSTREAM_FAILURE
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["upload", "result"])
async def test_http_parser_rejects_download_or_upload_http_failure(phase: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            receipt: Final = (
                _task_payload("waiting-file", upload={"url": _UPLOAD, "headers": {}})
                if phase == "upload"
                else _task_payload("pending")
            )
            return httpx.Response(202, json=receipt)
        if request.url.path == _TASK:
            assert phase == "result"
            return httpx.Response(200, json=_task_payload("completed", result_url=_RESULT))
        assert (request.method, request.url.path) == (("PUT", _UPLOAD) if phase == "upload" else ("GET", _RESULT))
        return httpx.Response(409, json={"error": {"code": "not_available", "message": "Internal details"}})

    parser: Final = HttpMinerUDocumentParser(base_url="https://fixture.invalid", transport=httpx.MockTransport(handler))

    assert await parser.parse("document.pdf", b"pdf", "application/pdf") == ParseFailure(
        ParseFailureKind.UPSTREAM_FAILURE
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["submit", "upload", "poll", "result"])
async def test_http_parser_enforces_total_timeout(monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    monkeypatch.delattr(asyncio, "timeout", raising=False)
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and phase != "submit":
            monkeypatch.setattr(time, "monotonic", lambda: 104.0)
            return httpx.Response(202, json=_task_payload("waiting-file", upload={"url": _UPLOAD, "headers": {}}))
        if request.method == "PUT" and phase != "upload":
            monkeypatch.setattr(time, "monotonic", lambda: 106.0)
            return httpx.Response(204)
        if request.url.path == _TASK and phase == "result":
            monkeypatch.setattr(time, "monotonic", lambda: 108.0)
            return httpx.Response(200, json=_task_payload("completed", result_url=_RESULT))
        monkeypatch.setattr(time, "monotonic", lambda: 111.0)
        await asyncio.Future[None]()
        pytest.fail("The total deadline must cancel the request")

    parser: Final = HttpMinerUDocumentParser(
        base_url="https://fixture.invalid",
        timeout_seconds=10,
        transport=httpx.MockTransport(handler),
    )

    assert await parser.parse("document.pdf", b"pdf", "application/pdf") == ParseFailure(ParseFailureKind.TIMEOUT)


@pytest.mark.asyncio
async def test_tool_result_pdf_reaches_chat_as_text_without_changing_other_content() -> None:
    parser: Final = RecordingParser("Extracted document")
    interceptor: Final = MinerUDocumentInterceptor(parser=parser)
    pdf: Final = {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": base64.b64encode(b"pdf-content").decode(),
        },
    }
    image: Final = {"type": "image", "source": {"type": "url", "url": "https://fixture.invalid/image.png"}}
    before: Final = {"type": "text", "text": "Before"}
    after: Final = {"type": "text", "text": "After"}
    tool_result: Final = {
        "type": "tool_result",
        "tool_use_id": "call_document",
        "is_error": False,
        "content": [before, pdf, image, after],
    }
    request: Final = {"messages": [{"role": "user", "content": [tool_result]}]}
    extracted: Final = {"type": "text", "text": "<document>\nExtracted document\n</document>"}
    expected_messages: Final = [
        {
            "role": "user",
            "content": [
                {**tool_result, "content": [before, extracted, image, after]},
            ],
        }
    ]

    result: Final = await interceptor.async_pre_call_hook(None, None, request, "anthropic_messages")

    assert result == {"messages": expected_messages}
    assert request == {"messages": [{"role": "user", "content": [tool_result]}]}
    assert tool_result["content"] == [before, pdf, image, after]
    assert parser.documents == [b"pdf-content"]
    assert LiteLLMAnthropicMessagesAdapter().translate_anthropic_messages_to_openai(result["messages"]) == [
        {
            "role": "tool",
            "tool_call_id": "call_document",
            "content": [
                before,
                extracted,
                {"type": "image_url", "image_url": {"url": "https://fixture.invalid/image.png"}},
                after,
            ],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded, limit, status", [("invalid!", 100, 400), ("cGRm", 1, 413)])
async def test_tool_result_pdf_obeys_document_validation(encoded: str, limit: int, status: int) -> None:
    parser: Final = RecordingParser("unused")
    interceptor: Final = MinerUDocumentInterceptor(parser=parser, max_file_bytes=limit)
    request: Final = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_document",
                        "content": [
                            {
                                "type": "document",
                                "source": {"type": "base64", "media_type": "application/pdf", "data": encoded},
                            }
                        ],
                    }
                ],
            }
        ]
    }

    with pytest.raises(DocumentInterceptionError) as error:
        await interceptor.async_pre_call_hook(None, None, request, "anthropic_messages")

    assert error.value.status_code == status
    assert parser.documents == []
