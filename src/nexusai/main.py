import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import openai
import uvicorn
from fastapi import FastAPI
from loguru import logger

from nexusai.api import chat, health
from nexusai.api.errors import (
    ERROR_RESPONSES,
    document_problem_media_type,
    register_exception_handlers,
)
from nexusai.config import Settings
from nexusai.llm.openai import OpenAIProvider
from nexusai.services.chat import LLMChatService


def configure_logging(settings: Settings) -> None:
    logger.remove()
    logger.add(sys.stderr, diagnose=settings.environment == "local")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    async with openai.AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        timeout=settings.llm_timeout_s,
        max_retries=0,  # for now
    ) as client:
        app.state.chat_service = LLMChatService(
            provider=OpenAIProvider(client=client), model=settings.llm_openai_model
        )
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings=settings)
    app = FastAPI(title=settings.app_name, responses=ERROR_RESPONSES, lifespan=lifespan)
    app.state.settings = settings
    app.include_router(health.router)
    app.include_router(chat.router)
    logger.info(f"{settings.app_name} created for environment '{settings.environment}'")
    register_exception_handlers(app=app)
    document_problem_media_type(app)
    return app


def run() -> None:
    settings = Settings()
    uvicorn.run(
        "nexusai.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        reload=settings.environment == "local",
        reload_dirs=["src"],
    )
