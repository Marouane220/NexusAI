from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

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


class FieldError(BaseModel):
    detail: str = Field(description="What is wrong with this value")
    pointer: str | None = Field(
        default=None,
        description="JSON Pointer to the invalid value in the request body",
    )
    parameter: str | None = Field(
        default=None,
        description="Name of the invalid query, path, header or cookie parameter",
    )


class ProblemDetails(BaseModel):
    type: str = Field(description="URI reference that identifies the problem type.")
    status: int = Field(description="HTTP status code")
    title: str = Field(description="Human readable summary of the problem type")
    detail: str = Field(
        description="Human readable explanation specific to this occurrence of the problem"
    )
    instance: str = Field(
        description="A URI reference that identifies the specific occurrence"
        " of the problem.",
    )
    errors: list[FieldError] | None = Field(
        default=None,
        description="One entry per invalid value, only for validation errors",
    )
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "type": "https://api.example.org/foo/bar/example-problem",
                "title": "Internal Server Error",
                "status": 500,
                "detail": "An unexpected error occurred while processing the request",
                "instance": "/example/path",
            },
        }
    )


class NotFoundError(Exception):
    def __init__(self, resource: str, id: str) -> None:
        super().__init__(f"{resource} '{id}' was not found.")
        self.resource = resource
        self.id = id


def problem_response(
    request: Request,
    type: str,
    status: int,
    title: str,
    detail: str,
    headers: Mapping[str, str] | None = None,
    errors: list[FieldError] | None = None,
) -> JSONResponse:
    content = ProblemDetails(
        type=type,
        status=status,
        title=title,
        detail=detail,
        instance=request.url.path,
        errors=errors,
    )
    return JSONResponse(
        content=content.model_dump(exclude_none=True),
        status_code=status,
        headers=headers,
        media_type="application/problem+json",
    )


OUR_PROBLEM = "The assistant is unavailable."

LLM_ERROR_RESPONSES: dict[type[LLMError], tuple[int, str]] = {
    LLMTimeoutError: (
        504,
        "The assistant took too long to answer. Please try again.",
    ),
    LLMRateLimitedError: (
        503,
        "The assistant is busy. Please try again in a moment.",
    ),
    LLMUnavailableError: (
        503,
        "The assistant is temporarily unavailable. Please try again in a few minutes.",
    ),
    LLMInvalidResponseError: (
        502,
        "The assistant couldn't produce a valid answer. Please try again.",
    ),
    LLMOutOfCreditError: (503, OUR_PROBLEM),
    LLMAuthError: (500, OUR_PROBLEM),
}


async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    logger.opt(exception=exc).error(
        f"{type(exc).__name__} on {request.method} {request.url.path}"
    )
    status, detail = LLM_ERROR_RESPONSES.get(type(exc), (500, OUR_PROBLEM))
    return problem_response(
        request=request,
        type="/problems/assistant-unavailable",
        status=status,
        title="Assistant Unavailable",
        detail=detail,
    )


async def content_rejected_handler(
    request: Request, exc: LLMBadContentError
) -> JSONResponse:
    logger.warning(f"Content rejected on {request.method} {request.url.path}: {exc}")
    return problem_response(
        request=request,
        type="/problems/content-rejected",
        status=422,
        title="Content Rejected",
        detail="The assistant can't answer this message. Try rephrasing it.",
    )


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    return problem_response(
        request=request,
        type="about:blank",
        status=exc.status_code,
        title=HTTPStatus(exc.status_code).phrase,
        detail=str(exc.detail),
        headers=exc.headers,
    )


async def not_found_handler(request: Request, exc: NotFoundError) -> JSONResponse:
    return problem_response(
        request=request,
        type="/problems/resource-not-found",
        status=404,
        title="Resource Not Found",
        detail=str(exc),
    )


def to_field_error(error: dict) -> FieldError:
    source, *path = error["loc"]
    if source == "body":
        # RFC 6901: "~" and "/" inside a key are escaped as "~0" and "~1".
        keys = [str(key).replace("~", "~0").replace("/", "~1") for key in path]
        return FieldError(
            detail=error["msg"], pointer="#" + "".join(f"/{key}" for key in keys)
        )
    return FieldError(detail=error["msg"], parameter=".".join(str(key) for key in path))


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    errors = exc.errors()

    for error in errors:
        if error["type"] == "json_invalid":
            return problem_response(
                request=request,
                type="/problems/malformed-json",
                status=400,
                title="Malformed JSON",
                detail=f"The request body is not valid JSON: {error['ctx']['error']}.",
            )

    return problem_response(
        request=request,
        type="/problems/validation-error",
        status=422,
        title="Validation Error",
        detail=f"The request has {len(errors)} invalid value(s).",
        errors=[to_field_error(error) for error in errors],
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.opt(exception=exc).error(
        f"Unhandled error on {request.method} {request.url.path}"
    )
    return problem_response(
        request=request,
        type="about:blank",
        status=500,
        title="Internal Server Error",
        detail="An unexpected error occurred.",
    )


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    "default": {"model": ProblemDetails, "description": "Any error"}
}


def document_problem_media_type(app: FastAPI) -> None:
    """Document errors as application/problem+json, FastAPI always writes application/json."""
    generate_openapi = app.openapi

    def openapi() -> dict:
        schema = generate_openapi()
        for path in schema["paths"].values():
            for operation in path.values():
                content = operation["responses"]["default"]["content"]
                if "application/json" in content:
                    content["application/problem+json"] = content.pop(
                        "application/json"
                    )
        return schema

    app.openapi = openapi  # type: ignore[method-assign]


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(NotFoundError, not_found_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, validation_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(LLMBadContentError, content_rejected_handler)  # type: ignore[arg-type]
    app.add_exception_handler(LLMError, llm_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, unhandled_exception_handler)
