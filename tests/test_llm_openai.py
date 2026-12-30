import asyncio
import json
import time
from typing import Any

import httpx2
import openai
import pytest

from nexusai.llm.errors import (
    LLMAuthError,
    LLMError,
    LLMInvalidResponseError,
    LLMOutOfCreditError,
    LLMRateLimitedError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from nexusai.llm.openai import OUT_OF_CREDIT_CODES, OpenAIProvider, to_llm_error
from nexusai.llm.provider import LLMRequest, LLMResponse, Message, TokenUsage

REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/responses")

TEXT = {"type": "output_text", "text": "30 days", "annotations": []}
REFUSAL = {"type": "refusal", "refusal": "I can't help with that."}
REASONING = {"id": "rs_1", "type": "reasoning", "summary": []}


def status_error(
    cls: type[openai.APIStatusError],
    status: int,
    code: str | None = None,
    type: str | None = None,
) -> openai.APIStatusError:
    """Build the error the SDK raises when OpenAI answers with this status."""
    response = httpx2.Response(status, request=REQUEST)
    return cls("boom", response=response, body={"code": code, "type": type})


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (openai.APITimeoutError(request=REQUEST), LLMTimeoutError),
        (openai.APIConnectionError(request=REQUEST), LLMUnavailableError),
        (status_error(openai.AuthenticationError, 401), LLMAuthError),
        (status_error(openai.PermissionDeniedError, 403), LLMAuthError),
        (status_error(openai.NotFoundError, 404, code="model_not_found"), LLMError),
        (
            status_error(openai.RateLimitError, 429, code="slow_down"),
            LLMRateLimitedError,
        ),
        (status_error(openai.RateLimitError, 429), LLMRateLimitedError),
        (status_error(openai.InternalServerError, 503), LLMUnavailableError),
    ],
)
def test_openai_error_becomes_ours(
    error: openai.APIError, expected: type[LLMError]
) -> None:
    result = to_llm_error(error)

    assert type(result) is expected
    assert str(result) == str(error)


@pytest.mark.parametrize("code", sorted(OUT_OF_CREDIT_CODES))
def test_429_with_a_billing_code_is_out_of_credit(code: str) -> None:
    error = status_error(openai.RateLimitError, 429, code=code)

    assert type(to_llm_error(error)) is LLMOutOfCreditError


def test_429_with_the_quota_type_is_out_of_credit() -> None:
    error = status_error(openai.RateLimitError, 429, type="insufficient_quota")

    assert type(to_llm_error(error)) is LLMOutOfCreditError


def make_message(*content: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": list(content),
    }


def make_body(*output: dict[str, Any], **changes: Any) -> dict[str, Any]:
    body = {
        "id": "resp_1",
        "object": "response",
        "created_at": 100,
        "model": "gpt-6-luna",
        "status": "completed",
        "output": list(output),
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }
    return body | changes


class FakeNetwork:
    def __init__(self, answer: dict[str, Any] | Exception, delay_ms: float = 0) -> None:
        self.answer = answer
        self.delay_ms = delay_ms
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        time.sleep(self.delay_ms / 1000)
        if isinstance(self.answer, Exception):
            raise self.answer
        return httpx2.Response(
            200, json=self.answer, headers={"x-request-id": "req_abc"}
        )


def generate(network: FakeNetwork) -> LLMResponse:
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(network))
    client = openai.AsyncOpenAI(api_key="test", max_retries=0, http_client=http_client)
    request = LLMRequest(
        instructions="Be brief.",
        messages=[Message(role="user", content="What is our refund policy?")],
        model="gpt-6-luna",
        max_output_tokens=100,
    )
    return asyncio.run(OpenAIProvider(client).generate(request))


@pytest.mark.parametrize(
    "output",
    [[make_message(TEXT)], [REASONING, make_message(TEXT)]],
    ids=["text only", "reasoning first"],
)
def test_normal_answer(output: list[dict[str, Any]]) -> None:
    response = generate(FakeNetwork(make_body(*output)))

    assert response.text == "30 days"
    assert response.model == "gpt-6-luna"
    assert response.token_usage == TokenUsage(input_tokens=10, output_tokens=5)
    assert response.finish_reason == "completed"
    assert response.provider_request_id == "req_abc"


def test_request_sent_to_openai() -> None:
    network = FakeNetwork(make_body(make_message(TEXT)))

    generate(network)

    [request] = network.requests
    assert request.url.path == "/v1/responses"
    assert json.loads(request.content) == {
        "instructions": "Be brief.",
        "input": [{"role": "user", "content": "What is our refund policy?"}],
        "model": "gpt-6-luna",
        "max_output_tokens": 100,
    }


def test_refusal_is_filtered() -> None:
    response = generate(FakeNetwork(make_body(make_message(REFUSAL))))

    assert response.finish_reason == "filtered"


@pytest.mark.parametrize(
    ("reason", "expected"),
    [("max_output_tokens", "cut_off"), ("content_filter", "filtered")],
)
def test_incomplete_answer(reason: str, expected: str) -> None:
    body = make_body(
        make_message(TEXT), status="incomplete", incomplete_details={"reason": reason}
    )

    assert generate(FakeNetwork(body)).finish_reason == expected


def test_failed_answer_reports_the_real_cause() -> None:
    body = make_body(
        status="failed",
        usage=None,
        error={"code": "server_error", "message": "something broke"},
    )

    with pytest.raises(LLMInvalidResponseError, match="server_error"):
        generate(FakeNetwork(body))


def test_answer_without_usage_is_invalid() -> None:
    body = make_body(make_message(TEXT), usage=None)

    with pytest.raises(LLMInvalidResponseError, match="no usage"):
        generate(FakeNetwork(body))


def test_network_timeout_becomes_ours() -> None:
    with pytest.raises(LLMTimeoutError) as caught:
        generate(FakeNetwork(httpx2.ReadTimeout("too slow")))

    assert isinstance(caught.value.__cause__, openai.APITimeoutError)


def test_latency_is_in_milliseconds() -> None:
    network = FakeNetwork(make_body(make_message(TEXT)), delay_ms=20)

    assert generate(network).latency_ms >= 20
