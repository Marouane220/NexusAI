import pytest
from fastapi.testclient import TestClient

from nexusai.api.dependencies import get_chat_service
from nexusai.config import Settings
from nexusai.main import create_app
from nexusai.services.chat import ChatAnswer, Citation


class SpyChatService:
    """Records the messages it receives and returns a known answer."""

    def __init__(self):
        self.messages = []

    async def answer(self, message: str) -> ChatAnswer:
        self.messages.append(message)
        return ChatAnswer(
            answer="spy answer",
            citations=[
                Citation(
                    document_id="POL-0042", title="Refund policy", passage="30 days"
                )
            ],
        )


@pytest.fixture
def spy():
    return SpyChatService()


@pytest.fixture
def client(spy):
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[get_chat_service] = lambda: spy
    return TestClient(app)


def test_returns_the_service_answer(client):
    response = client.post("/v1/chat", json={"message": "What is our refund policy?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "spy answer",
        "citations": [
            {"document_id": "POL-0042", "title": "Refund policy", "passage": "30 days"}
        ],
    }


def test_service_receives_the_stripped_message(client, spy):
    client.post("/v1/chat", json={"message": "  hi  "})

    assert spy.messages == ["hi"]


@pytest.mark.parametrize("message", ["", "   ", "x" * 501])
def test_invalid_message_never_reaches_the_service(client, spy, message):
    response = client.post("/v1/chat", json={"message": message})

    assert response.status_code == 422
    assert response.json()["errors"][0]["pointer"] == "#/message"
    assert spy.messages == []


def test_longest_allowed_message(client):
    response = client.post("/v1/chat", json={"message": "x" * 500})

    assert response.status_code == 200


def test_identity_in_the_body_is_rejected(client, spy):
    response = client.post("/v1/chat", json={"message": "hi", "user_id": "u_alice"})

    assert response.status_code == 422
    assert response.json()["errors"][0]["pointer"] == "#/user_id"
    assert spy.messages == []


def test_default_service_is_wired():
    client = TestClient(create_app(Settings(environment="test")))

    response = client.post("/v1/chat", json={"message": "hi"})

    assert response.status_code == 200
    assert response.json()["answer"]
