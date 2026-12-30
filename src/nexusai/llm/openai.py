import time

import openai
from openai.types.responses import Response

from nexusai.llm.errors import (
    LLMAuthError,
    LLMError,
    LLMInvalidResponseError,
    LLMOutOfCreditError,
    LLMRateLimitedError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from nexusai.llm.provider import FinishReason, LLMRequest, LLMResponse, TokenUsage

OUT_OF_CREDIT_CODES = {
    "credit_balance_exhausted",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
}


def to_llm_error(error: openai.APIError) -> LLMError:
    """Translate an OpenAI SDK error into one of ours."""
    if isinstance(error, openai.APITimeoutError):
        return LLMTimeoutError(str(error))
    elif isinstance(error, openai.APIConnectionError):
        return LLMUnavailableError(str(error))
    elif isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return LLMAuthError(str(error))
    elif isinstance(error, openai.RateLimitError):
        # Retrying won't help here.
        if error.code in OUT_OF_CREDIT_CODES or error.type == "insufficient_quota":
            return LLMOutOfCreditError(str(error))
        return LLMRateLimitedError(str(error))
    elif isinstance(error, openai.InternalServerError):
        return LLMUnavailableError(str(error))
    return LLMError(str(error))


def has_refusal(response: Response) -> bool:
    for item in response.output:
        if item.type != "message":
            continue
        for part in item.content:
            if part.type == "refusal":
                return True
    return False


def to_finish_reason(response: Response) -> FinishReason:
    if has_refusal(response):
        return "filtered"
    if response.status == "completed":
        return "completed"

    details = response.incomplete_details
    reason = details.reason if details else None
    if response.status == "incomplete" and reason == "max_output_tokens":
        return "cut_off"
    if response.status == "incomplete" and reason == "content_filter":
        return "filtered"
    raise LLMInvalidResponseError(
        f"OpenAI answer {response.id} ended with status={response.status}, "
        f"reason={reason}, error={response.error}"
    )


class OpenAIProvider:
    def __init__(self, client: openai.AsyncOpenAI) -> None:
        self._client = client

    async def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        try:
            response = await self._client.responses.create(
                instructions=request.instructions,
                input=[
                    {"role": m.role, "content": m.content} for m in request.messages
                ],
                model=request.model,
                max_output_tokens=request.max_output_tokens,
            )
        except openai.APIError as error:
            raise to_llm_error(error) from error
        latency_ms = (time.perf_counter() - start) * 1000
        finish_reason = to_finish_reason(response)
        if response.usage is None:
            raise LLMInvalidResponseError(f"OpenAI answer {response.id} has no usage")

        return LLMResponse(
            text=response.output_text,
            model=response.model,
            token_usage=TokenUsage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            provider_request_id=response._request_id,
        )
