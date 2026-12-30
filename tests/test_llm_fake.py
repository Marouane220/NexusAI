import asyncio

import pytest

from nexusai.llm.errors import LLMTimeoutError
from nexusai.llm.fake import FakeLLMProvider
from nexusai.llm.provider import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    Message,
    TokenUsage,
)


def make_request(content: str = "hi") -> LLMRequest:
    return LLMRequest(
        instructions="Be brief.",
        messages=[Message(role="user", content=content)],
        model="fake-model",
        max_output_tokens=100,
    )


def make_response(text: str) -> LLMResponse:
    return LLMResponse(
        text=text,
        model="fake-model",
        token_usage=TokenUsage(input_tokens=1, output_tokens=1),
        finish_reason="completed",
        latency_ms=1,
        provider_request_id=None,
    )


def generate(provider: LLMProvider, request: LLMRequest) -> LLMResponse:
    return asyncio.run(provider.generate(request))


def test_answers_come_back_in_order() -> None:
    fake = FakeLLMProvider([make_response("first"), make_response("second")])

    assert generate(fake, make_request()).text == "first"
    assert generate(fake, make_request()).text == "second"


def test_scripted_error_is_raised() -> None:
    fake = FakeLLMProvider([LLMTimeoutError("no answer after 30 s")])

    with pytest.raises(LLMTimeoutError, match="30 s"):
        generate(fake, make_request())


def test_requests_are_recorded() -> None:
    fake = FakeLLMProvider([make_response("a"), make_response("b")])

    generate(fake, make_request("question 1"))
    generate(fake, make_request("question 2"))

    assert fake.requests == [make_request("question 1"), make_request("question 2")]


def test_one_call_too_many_fails() -> None:
    fake = FakeLLMProvider([make_response("only one")])
    generate(fake, make_request())

    with pytest.raises(AssertionError, match="more often"):
        generate(fake, make_request())


def test_the_callers_script_is_not_modified() -> None:
    script = [make_response("a")]

    generate(FakeLLMProvider(script), make_request())

    assert len(script) == 1
