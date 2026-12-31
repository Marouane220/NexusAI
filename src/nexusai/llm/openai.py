import time
from typing import cast

import openai
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseInputItemParam,
    ResponseReasoningItemParam,
)

from nexusai.llm.errors import (
    LLMAuthError,
    LLMError,
    LLMInvalidResponseError,
    LLMOutOfCreditError,
    LLMRateLimitedError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from nexusai.llm.provider import (
    ConversationItem,
    FinishReason,
    LLMRequest,
    LLMResponse,
    Message,
    Reasoning,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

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


def has_tool_call(response: Response) -> bool:
    return any(item.type == "function_call" for item in response.output)


def to_finish_reason(response: Response) -> FinishReason:
    if has_refusal(response):
        return "filtered"
    if response.status == "completed":
        if has_tool_call(response):
            return "tool_calls"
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


def to_openai_tool(tool: ToolDefinition) -> FunctionToolParam:
    return {
        "type": "function",
        "name": tool.name,
        "parameters": tool.parameters,
        "description": tool.description,
        "strict": True,
    }


def to_openai_item(item: ConversationItem) -> ResponseInputItemParam:
    if isinstance(item, Message):
        return {"role": item.role, "content": item.content}

    elif isinstance(item, ToolCall):
        return {
            "type": "function_call",
            "call_id": item.call_id,
            "name": item.name,
            "arguments": item.arguments,
        }
    elif isinstance(item, Reasoning):
        return cast(ResponseReasoningItemParam, item.data)
    return {
        "type": "function_call_output",
        "call_id": item.call_id,
        "output": item.output,
    }


def to_our_items(response: Response) -> list[ConversationItem]:
    items: list[ConversationItem] = []
    for item in response.output:
        if item.type == "reasoning":
            data = item.model_dump(mode="json", exclude_unset=True)
            items.append(Reasoning(data=data))
        elif item.type == "function_call":
            items.append(
                ToolCall(call_id=item.call_id, name=item.name, arguments=item.arguments)
            )
        elif item.type == "message":
            text = "".join(p.text for p in item.content if p.type == "output_text")
            if text:
                items.append(Message(role="assistant", content=text))
    return items


class OpenAIProvider:
    def __init__(self, client: openai.AsyncOpenAI) -> None:
        self._client = client

    async def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        try:
            response = await self._client.responses.create(
                instructions=request.instructions,
                input=[to_openai_item(item) for item in request.messages],
                model=request.model,
                max_output_tokens=request.max_output_tokens,
                tools=[to_openai_tool(tool) for tool in request.tools],
                store=False,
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
            items=to_our_items(response),
        )
