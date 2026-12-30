from typing import Protocol

from loguru import logger
from pydantic import BaseModel

from nexusai.llm.errors import LLMBadContentError, LLMInvalidResponseError
from nexusai.llm.provider import LLMProvider, LLMRequest, Message


class Citation(BaseModel):
    document_id: str
    title: str
    passage: str


class ChatAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    truncated: bool = False


class ChatService(Protocol):
    async def answer(self, message: str) -> ChatAnswer: ...


SYSTEM_PROMPT = """\
You are NexusAI, an assistant that answers employees' questions at work.
Answer clearly and briefly.
If you don't know the answer, say so. Never invent facts, policies or sources."""
MAX_OUTPUT_TOKENS = 1000


class LLMChatService:
    def __init__(self, provider: LLMProvider, model: str) -> None:
        self._provider = provider
        self._model = model

    async def answer(self, message: str) -> ChatAnswer:
        request = LLMRequest(
            instructions=SYSTEM_PROMPT,
            messages=[Message(role="user", content=message)],
            model=self._model,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
        response = await self._provider.generate(request)
        logger.info(
            f"LLM call: model={response.model}"
            f" input_tokens={response.token_usage.input_tokens}"
            f" output_tokens={response.token_usage.output_tokens}"
            f" latency_ms={response.latency_ms:.0f}"
            f" finish_reason={response.finish_reason}"
            f" request_id={response.provider_request_id}"
        )

        if response.finish_reason == "filtered":
            raise LLMBadContentError(f"{response.model} blocked the content")
        if not response.text.strip():
            raise LLMInvalidResponseError(
                f"{response.model} returned no text ({response.finish_reason})"
            )

        truncated = response.finish_reason == "cut_off"
        if truncated:
            logger.warning(f"Answer cut off at {MAX_OUTPUT_TOKENS} tokens")
        return ChatAnswer(answer=response.text, citations=[], truncated=truncated)
