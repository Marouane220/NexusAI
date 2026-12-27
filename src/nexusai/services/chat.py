from typing import Protocol

from pydantic import BaseModel


class Citation(BaseModel):
    document_id: str
    title: str
    passage: str


class ChatAnswer(BaseModel):
    answer: str
    citations: list[Citation]


class ChatService(Protocol):
    async def answer(self, message: str) -> ChatAnswer: ...


class FakeChatService:
    async def answer(self, message: str) -> ChatAnswer:
        return ChatAnswer(
            answer="Fixed Answer",
            citations=[
                Citation(
                    document_id="doc_1234",
                    title="title example",
                    passage="passage-1234",
                )
            ],
        )
