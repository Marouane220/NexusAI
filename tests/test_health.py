import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nexusai.config import Settings
from nexusai.main import create_app


@pytest.fixture
def client(app):
    return TestClient(app)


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


def test_missing_openai_key_fails_at_startup(monkeypatch):
    monkeypatch.delenv("NEXUSAI_OPENAI_API_KEY")

    with pytest.raises(ValidationError, match="openai_api_key"):
        Settings(_env_file=None, environment="test")


def test_openai_key_is_hidden_when_printed(monkeypatch):
    monkeypatch.setenv("NEXUSAI_OPENAI_API_KEY", "sk-secret")

    settings = Settings(_env_file=None, environment="test")

    assert "sk-secret" not in repr(settings)
    assert settings.openai_api_key.get_secret_value() == "sk-secret"


def test_llm_defaults(monkeypatch):
    monkeypatch.delenv("NEXUSAI_LLM_OPENAI_MODEL", raising=False)
    monkeypatch.delenv("NEXUSAI_LLM_TIMEOUT_S", raising=False)

    settings = Settings(_env_file=None, environment="test")

    assert settings.llm_openai_model == "gpt-6-luna"
    assert settings.llm_timeout_s == 30


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_TIMEOUT_S", "0"),
        ("LLM_TIMEOUT_S", "-5"),
        ("LLM_TIMEOUT_S", "fast"),
        ("LLM_OPENAI_MODEL", ""),
    ],
)
def test_invalid_llm_setting_rejected(monkeypatch, name, value):
    monkeypatch.setenv(f"NEXUSAI_{name}", value)

    with pytest.raises(ValidationError, match=name.lower()):
        Settings(_env_file=None, environment="test")
