from typing import Annotated

from fastapi import Depends

from nexusai.services.chat import ChatService, FakeChatService

_chat_answer = FakeChatService()


def get_chat_service() -> ChatService:
    return _chat_answer


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
