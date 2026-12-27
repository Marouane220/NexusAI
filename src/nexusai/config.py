from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NEXUSAI_", env_file=".env")

    app_name: str = "NexusAI"
    environment: Literal["local", "test", "production"]
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
