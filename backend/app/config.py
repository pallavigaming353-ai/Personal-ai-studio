from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ASTRA AI 6.2"
    app_version: str = "0.4.0"
    model_provider: str = "ollama"
    compatible_api_base_url: str = "https://api.groq.com/openai/v1"
    compatible_api_key: str = ""
    compatible_model: str = "openai/gpt-oss-20b"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    request_timeout_seconds: float = 180.0
    model_max_output_tokens: int = Field(default=2048, ge=128, le=8192)
    model_temperature: float = Field(default=0.35, ge=0.0, le=2.0)
    model_top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    model_repeat_penalty: float = Field(default=1.08, ge=0.5, le=2.0)
    workspace_dir: str = "../workspaces"
    astra_access_key: str = ""
    cors_allowed_origins: str = ""

    @property
    def cors_allowed_origins_list(self) -> list[str]:
        return [
            origin.strip().rstrip("/")
            for origin in self.cors_allowed_origins.split(",")
            if origin.strip()
        ]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
