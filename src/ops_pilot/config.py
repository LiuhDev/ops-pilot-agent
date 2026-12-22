from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"

    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    reranking_api_key: str = ""
    reranking_base_url: str = "https://api.siliconflow.cn/v1"
    reranking_model: str = "BAAI/bge-reranker-v2-m3"

    database_url: str = "postgresql://opspilot:opspilot_dev_password@127.0.0.1:5433/opspilot"
    redis_url: str = "redis://127.0.0.1:6380/0"

    tool_backend: Literal["local", "mes_http", "mcp_stdio", "mcp_http"] = "local"
    mes_base_url: str = "http://127.0.0.1:8081"
    mes_api_key: str = "opspilot-mes-dev-key"
    mcp_server_url: str = "http://127.0.0.1:8082/mcp"


settings = Settings()
