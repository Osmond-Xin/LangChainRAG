from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Always locate .env relative to the project root, regardless of cwd.
_PROJECT_ROOT = Path(__file__).parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    # LLM: MiniMax M2.7 via OpenAI-compatible proxy
    api_url: str = "https://mini.niagaradataanalyst.com/v1"
    model_name: str = "MiniMax-M2.7"
    api_key: str = ""
    api_proxy_token: str = ""

    # Embedding provider: "minimax" | "local"
    # "local" uses BAAI/bge-m3 (free, strong Chinese support)
    # "minimax" uses embo-01 via the same proxy endpoint
    embedding_provider: str = "local"

    # ChromaDB — absolute path so the server works from any cwd
    chroma_persist_dir: str = str(_PROJECT_ROOT / "data/chroma_db")
    chroma_collection_name: str = "meditation_segments"

    # Pluto project product directory
    pluto_product_dir: str = ""

    model_config = SettingsConfigDict(env_file=str(_ENV_FILE), env_file_encoding="utf-8")


settings = Settings()
