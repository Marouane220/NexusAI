from typing import Literal, Protocol

from pydantic import BaseModel, Field

FinishReason = Literal["completed", "cut_off", "filtered"]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int


class LLMRequest(BaseModel):
    instructions: str
    messages: list[Message]
    model: str
    max_output_tokens: int = Field(gt=0)


class LLMResponse(BaseModel):
    text: str
    model: str
    token_usage: TokenUsage
    finish_reason: FinishReason
    latency_ms: float
    provider_request_id: str | None


class LLMProvider(Protocol):
    async def generate(self, request: LLMRequest) -> LLMResponse: ...
