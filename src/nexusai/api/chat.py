from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from nexusai.api.dependencies import ChatServiceDep
from nexusai.services.chat import ChatAnswer

router = APIRouter(prefix="/v1", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


@router.post("/chat")
async def answer_message(body: ChatRequest, chatservice: ChatServiceDep) -> ChatAnswer:
    answer = await chatservice.answer(body.message)
    return answer
