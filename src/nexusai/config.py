from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NEXUSAI_", env_file=".env")

    app_name: str = "NexusAI"
    environment: Literal["local", "test", "production"]
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    openai_api_key: SecretStr = Field(min_length=1)
    llm_openai_model: str = Field(default="gpt-6-luna", min_length=1)
    llm_timeout_s: float = Field(default=30, gt=0)
