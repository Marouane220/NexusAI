import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger

from nexusai.api.errors import LLM_ERROR_RESPONSES
from nexusai.llm.errors import (
    LLMAuthError,
    LLMBadContentError,
    LLMError,
    LLMInvalidResponseError,
    LLMOutOfCreditError,
    LLMRateLimitedError,
    LLMTimeoutError,
    LLMUnavailableError,
)


class ForgottenError(LLMError):
    """A new error that nobody added to the status table."""


def get_response_when_raising(app: FastAPI, error: LLMError):

    @app.get("/test/llm")
    def fail():
        raise error

    return TestClient(app, raise_server_exceptions=False).get("/test/llm")


@pytest.fixture
def logs():
    messages = []
    sink_id = logger.add(messages.append, format="{level} {message}")
    yield messages
    logger.remove(sink_id)


@pytest.mark.parametrize(
    ("error_class", "status", "hint"),
    [
        (LLMTimeoutError, 504, "try again"),
        (LLMRateLimitedError, 503, "try again in a moment"),
        (LLMUnavailableError, 503, "try again in a few minutes"),
        (LLMInvalidResponseError, 502, "try again"),
        (LLMOutOfCreditError, 503, "is unavailable."),
        (LLMAuthError, 500, "is unavailable."),
        (ForgottenError, 500, "is unavailable."),
    ],
)
def test_provider_failure(app, error_class, status, hint):
    response = get_response_when_raising(app, error_class("key sk-secret"))

    assert response.status_code == status
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body["type"] == "/problems/assistant-unavailable"
    assert body["status"] == status
    assert hint in body["detail"]
    assert "sk-secret" not in response.text


def all_subclasses(cls):
    """Children, grandchildren, and so on."""
    for child in cls.__subclasses__():
        yield child
        yield from all_subclasses(child)


def test_every_llm_error_has_a_response(app):
    ours = {
        cls for cls in all_subclasses(LLMError) if cls.__module__.startswith("nexusai.")
    }

    missing = ours - LLM_ERROR_RESPONSES.keys() - app.exception_handlers.keys()

    assert missing == set()


def test_rejected_content_has_its_own_type(app):
    response = get_response_when_raising(app, LLMBadContentError("filter: violence"))

    assert response.status_code == 422
    assert response.json()["type"] == "/problems/content-rejected"
    assert "violence" not in response.text


def test_real_cause_is_logged(app, logs):
    get_response_when_raising(app, LLMAuthError("invalid API key"))

    errors = [log for log in logs if log.startswith("ERROR")]
    assert len(errors) == 1
    assert "LLMAuthError on GET /test/llm" in errors[0]
    assert "invalid API key" in errors[0]
