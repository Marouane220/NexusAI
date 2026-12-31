from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

FinishReason = Literal["completed", "cut_off", "filtered", "tool_calls"]


class Reasoning(BaseModel):
    data: dict[str, Any]


class ToolDefinition(BaseModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    name: str
    call_id: str
    arguments: str


class ToolResult(BaseModel):
    call_id: str
    output: str


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


ConversationItem = Message | Reasoning | ToolCall | ToolResult


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int


class LLMRequest(BaseModel):
    instructions: str
    messages: list[ConversationItem]
    model: str
    max_output_tokens: int = Field(gt=0)
    tools: list[ToolDefinition] = []


class LLMResponse(BaseModel):
    text: str
    model: str
    token_usage: TokenUsage
    finish_reason: FinishReason
    latency_ms: float
    provider_request_id: str | None
    items: list[ConversationItem] = []

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [item for item in self.items if isinstance(item, ToolCall)]


class LLMProvider(Protocol):
    async def generate(self, request: LLMRequest) -> LLMResponse: ...
