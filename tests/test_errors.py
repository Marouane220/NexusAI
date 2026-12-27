import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from pydantic import BaseModel

from nexusai.config import Settings
from nexusai.main import create_app

router = APIRouter(prefix="/test")


class Item(BaseModel):
    name: str
    quantity: int


@router.post("/items")
def create_item(item: Item) -> Item:
    return item


@router.post("/orders")
def create_order(items: list[Item]) -> int:
    return len(items)


@router.get("/search")
def search(limit: int) -> int:
    return limit


@router.get("/items/{item_id}")
def get_item(item_id: str):
    from nexusai.api.errors import NotFoundError

    raise NotFoundError("Item", item_id)


@router.get("/crash")
def crash():
    raise RuntimeError("password=secret123")


@pytest.fixture
def client():
    app = create_app(Settings(environment="test"))
    app.include_router(router)
    return TestClient(app, raise_server_exceptions=False)


def assert_problem(response, *, status, type, title, instance):
    """Check what every error response shares, and return the body."""
    assert response.status_code == status
    assert response.headers["content-type"] == "application/problem+json"

    body = response.json()
    assert body["type"] == type
    assert body["status"] == status
    assert body["title"] == title
    assert body["instance"] == instance
    assert body["detail"]
    return body


def test_missing_resource(client):
    response = client.get("/test/items/123")

    body = assert_problem(
        response,
        status=404,
        type="/problems/resource-not-found",
        title="Resource Not Found",
        instance="/test/items/123",
    )
    assert body["detail"] == "Item '123' was not found."


def test_one_invalid_field(client):
    response = client.post("/test/items", json={"name": "x", "quantity": "high"})

    body = assert_problem(
        response,
        status=422,
        type="/problems/validation-error",
        title="Validation Error",
        instance="/test/items",
    )
    assert len(body["errors"]) == 1
    assert body["errors"][0]["pointer"] == "#/quantity"
    assert "valid integer" in body["errors"][0]["detail"]
    assert "high" not in response.text


def test_all_invalid_fields_are_reported(client):
    response = client.post("/test/items", json={"quantity": "high"})

    body = assert_problem(
        response,
        status=422,
        type="/problems/validation-error",
        title="Validation Error",
        instance="/test/items",
    )
    assert len(body["errors"]) == 2
    assert {e["pointer"] for e in body["errors"]} == {"#/name", "#/quantity"}


def test_pointer_to_nested_field(client):
    response = client.post("/test/orders", json=[{"name": "x", "quantity": "high"}])

    assert response.json()["errors"][0]["pointer"] == "#/0/quantity"


def test_invalid_query_parameter(client):
    response = client.get("/test/search", params={"limit": "many"})

    body = assert_problem(
        response,
        status=422,
        type="/problems/validation-error",
        title="Validation Error",
        instance="/test/search",
    )
    assert body["errors"][0]["parameter"] == "limit"
    assert "pointer" not in body["errors"][0]


def test_malformed_json(client):
    response = client.post(
        "/test/items",
        content='{"name": "x",}',
        headers={"Content-Type": "application/json"},
    )

    body = assert_problem(
        response,
        status=400,
        type="/problems/malformed-json",
        title="Malformed JSON",
        instance="/test/items",
    )
    assert "errors" not in body


def test_unknown_route(client):
    response = client.get("/nope")

    assert_problem(
        response,
        status=404,
        type="about:blank",
        title="Not Found",
        instance="/nope",
    )


def test_crash_does_not_leak_details(client):
    response = client.get("/test/crash")

    body = assert_problem(
        response,
        status=500,
        type="about:blank",
        title="Internal Server Error",
        instance="/test/crash",
    )
    assert body["detail"] == "An unexpected error occurred."
    assert "secret123" not in response.text


def test_openapi_documents_our_error_format(client):
    schema = client.get("/openapi.json").json()

    responses = schema["paths"]["/test/items"]["post"]["responses"]
    assert "422" not in responses
    assert responses["default"]["content"] == {
        "application/problem+json": {
            "schema": {"$ref": "#/components/schemas/ProblemDetails"}
        }
    }


def test_wrong_method_keeps_allow_header(client):
    response = client.delete("/health/live")

    assert_problem(
        response,
        status=405,
        type="about:blank",
        title="Method Not Allowed",
        instance="/health/live",
    )
    assert response.headers["allow"] == "GET"
