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


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title=settings.app_name, responses=ERROR_RESPONSES)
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
