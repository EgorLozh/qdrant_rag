from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    embedding_base_url: str = "http://localhost:8080"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    vector_size: int = 1024
    embed_batch_max: int = 64
    embed_http_timeout_sec: float = 600.0
    chunk_size: int = 512
    chunk_overlap: int = 128
    max_upload_mb: int = 50
    upload_dir: str = "/tmp/rag_uploads"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
