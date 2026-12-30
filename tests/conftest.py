from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from loguru import logger

from nexusai.config import Settings
from nexusai.main import create_app


@pytest.fixture(autouse=True)
def fake_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEXUSAI_OPENAI_API_KEY", "test-key")


@pytest.fixture
def app() -> FastAPI:
    return create_app(Settings(_env_file=None, environment="test"))


@pytest.fixture
def logs() -> Iterator[list[str]]:
    messages: list[str] = []
    sink_id = logger.add(messages.append, format="{level} {message}")
    yield messages
    logger.remove(sink_id)
