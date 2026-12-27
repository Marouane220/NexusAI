import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nexusai.config import Settings
from nexusai.main import create_app


@pytest.fixture
def client():
    return TestClient(create_app(Settings(environment="test")))


def test_liveness(client):
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness(client):
    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_settings_read_from_environment(monkeypatch):
    monkeypatch.setenv("NEXUSAI_ENVIRONMENT", "production")

    assert Settings(_env_file=None).environment == "production"


def test_missing_environment_fails_at_startup(monkeypatch):
    monkeypatch.delenv("NEXUSAI_ENVIRONMENT", raising=False)

    with pytest.raises(ValidationError, match="environment"):
        create_app(Settings(_env_file=None))


def test_server_defaults(monkeypatch):
    monkeypatch.delenv("NEXUSAI_HOST", raising=False)
    monkeypatch.delenv("NEXUSAI_PORT", raising=False)

    settings = Settings(_env_file=None, environment="test")

    assert settings.host == "127.0.0.1"
    assert settings.port == 8000


@pytest.mark.parametrize("port", ["0", "70000", "http"])
def test_invalid_port_rejected(monkeypatch, port):
    monkeypatch.setenv("NEXUSAI_PORT", port)

    with pytest.raises(ValidationError, match="port"):
        Settings(_env_file=None, environment="test")


def test_invalid_environment_fails_at_startup(monkeypatch):
    monkeypatch.setenv("NEXUSAI_ENVIRONMENT", "staging")

    with pytest.raises(ValidationError, match="environment"):
        create_app(Settings(_env_file=None))
