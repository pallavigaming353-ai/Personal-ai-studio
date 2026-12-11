from functools import lru_cache
from urllib.parse import urlparse

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ASTRA AI 6.2"
    app_version: str = "0.4.0"
    model_provider: str = "astra_native"
    compatible_api_base_url: str = "https://api.groq.com/openai/v1"
    compatible_api_key: str = ""
    compatible_model: str = "openai/gpt-oss-20b"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    request_timeout_seconds: float = Field(default=180.0, gt=0, le=600)
    model_max_output_tokens: int = Field(default=2048, ge=128, le=8192)
    model_temperature: float = Field(default=0.35, ge=0.0, le=2.0)
    model_top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    model_repeat_penalty: float = Field(default=1.08, ge=0.5, le=2.0)
    workspace_dir: str = "../workspaces"
    native_model_dir: str = Field(default="../workspaces/astra-native", validation_alias="ASTRA_NATIVE_MODEL_DIR")
    database_url: str = ""
    astra_access_key: str = ""  # Deprecated; browser access uses server sessions.
    astra_admin_email: str = ""
    astra_admin_clerk_user_ids: str = ""
    astra_admin_password: str = ""  # Deprecated; Google/Clerk auth replaces password login.
    clerk_publishable_key: str = ""
    clerk_issuer: str = ""
    clerk_jwks_url: str = ""
    clerk_jwt_audience: str = ""
    astra_connector_encryption_key: str = ""
    astra_connector_allowed_hosts: str = ""
    cors_allowed_origins: str = "https://astra-ai-vxvy.onrender.com"
    gpu_worker_url: str = Field(default="", validation_alias="ASTRA_GPU_WORKER_URL")
    gpu_worker_token: str = Field(default="", validation_alias="ASTRA_GPU_WORKER_TOKEN")

    @field_validator("model_provider")
    @classmethod
    def validate_model_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"astra_native", "ollama", "openai_compatible"}:
            raise ValueError("MODEL_PROVIDER must be astra_native, ollama or openai_compatible")
        return normalized

    @field_validator("compatible_api_base_url", "ollama_base_url")
    @classmethod
    def validate_provider_url(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Provider base URL must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Provider base URL cannot contain credentials, query, or fragment")
        return value.strip().rstrip("/")

    @field_validator("gpu_worker_url")
    @classmethod
    def validate_gpu_worker_url(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            return ""
        parsed = urlparse(clean)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("ASTRA_GPU_WORKER_URL must be an absolute HTTPS URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("ASTRA_GPU_WORKER_URL cannot contain credentials, query, or fragment")
        return clean.rstrip("/")

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        clean = value.strip()
        if clean and not clean.startswith(("postgresql://", "postgres://")):
            raise ValueError("DATABASE_URL must be a PostgreSQL connection URL")
        return clean

    @field_validator("compatible_model", "ollama_model")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        clean = value.strip()
        if not clean or len(clean) > 256:
            raise ValueError("Configured model name must contain 1 to 256 characters")
        return clean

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
