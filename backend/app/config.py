from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration loaded from environment variables.

    This is intentionally generic so you can point it at any
    OpenAI-compatible LLM endpoint (Groq, NVIDIA, etc.).
    """

    # Neo4j
    neo4j_uri: str = Field(..., env="NEO4J_URI")
    neo4j_user: str = Field(..., env="NEO4J_USER")
    neo4j_password: str = Field(..., env="NEO4J_PASSWORD")
    neo4j_database: str = Field("neo4j", env="NEO4J_DATABASE")

    # LLM (OpenAI-compatible)
    llm_api_base: str = Field(..., env="LLM_API_BASE")
    llm_api_key: str = Field(..., env="LLM_API_KEY")
    llm_model: str = Field(..., env="LLM_MODEL")

    # Basic app config
    app_env: str = Field("dev", env="APP_ENV")

    class Config:
        env_file = str(Path(__file__).resolve().parents[2] / ".env")
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance."""
    return Settings()


settings = get_settings()

