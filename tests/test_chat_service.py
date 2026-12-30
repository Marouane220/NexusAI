import asyncio

import pytest

from nexusai.llm.errors import (
    LLMBadContentError,
    LLMError,
    LLMInvalidResponseError,
    LLMTimeoutError,
)
from nexusai.llm.fake import FakeLLMProvider
from nexusai.llm.provider import FinishReason, LLMResponse, Message, TokenUsage
from nexusai.services.chat import SYSTEM_PROMPT, ChatAnswer, LLMChatService


def make_response(
    text: str = "30 days", finish_reason: FinishReason = "completed"
) -> LLMResponse:
    return LLMResponse(
        text=text,
        model="fake-model",
        token_usage=TokenUsage(input_tokens=1, output_tokens=1),
        finish_reason=finish_reason,
        latency_ms=1,
        provider_request_id=None,
    )


def ask(output: LLMResponse | LLMError) -> ChatAnswer:
    service = LLMChatService(provider=FakeLLMProvider([output]), model="fake-model")
    return asyncio.run(service.answer("What is our refund policy?"))


def test_returns_the_model_answer() -> None:
    answer = ask(make_response("30 days"))

    assert answer == ChatAnswer(answer="30 days", citations=[], truncated=False)


def test_sends_our_rules_apart_from_the_user_message() -> None:
    fake = FakeLLMProvider([make_response()])
    service = LLMChatService(provider=fake, model="fake-model")

    asyncio.run(service.answer("What is our refund policy?"))

    [request] = fake.requests
    assert request.model == "fake-model"
    assert request.instructions == SYSTEM_PROMPT
    assert request.messages == [
        Message(role="user", content="What is our refund policy?")
    ]


def test_cut_off_answer_is_marked_truncated() -> None:
    answer = ask(make_response("Refunds are", finish_reason="cut_off"))

    assert answer.answer == "Refunds are"
    assert answer.truncated is True


@pytest.mark.parametrize("text", ["", "partial answer"])
def test_filtered_answer_is_rejected(text: str) -> None:
    with pytest.raises(LLMBadContentError):
        ask(make_response(text, finish_reason="filtered"))


@pytest.mark.parametrize("finish_reason", ["completed", "cut_off"])
@pytest.mark.parametrize("text", ["", " \n"])
def test_answer_without_text_is_invalid(text: str, finish_reason: FinishReason) -> None:
    with pytest.raises(LLMInvalidResponseError):
        ask(make_response(text, finish_reason=finish_reason))


def test_provider_error_goes_up_unchanged() -> None:
    error = LLMTimeoutError("no answer after 30 s")

    with pytest.raises(LLMError) as caught:
        ask(error)

    assert caught.value is error
