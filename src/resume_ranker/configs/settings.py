from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import ClassVar
from pathlib import Path

class Settings(BaseSettings):
    BASE_DIR: ClassVar[Path] = Path(__file__).parent.parent.parent.parent
    DATA_DIR: ClassVar[Path] = BASE_DIR / 'data'
    POSTGRES_DATABASE_URL: str = "postgresql+psycopg://resume_user:resume_pass@localhost:5434/resume_ranker"
    POSTGRES_ASYNC_DATABASE_URL: str = "postgresql+asyncpg://resume_user:resume_pass@localhost:5434/resume_ranker"

    MINIO_ENDPOINT: str = "http://localhost:9010"
    MINIO_ACCESS_KEY: str = "resume_user"
    MINIO_SECRET_KEY: str = "resume_pass"
    MINIO_BUCKET: str = "resumes"

    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-5.4-mini"
    EMBEDDING_MODEL: str = "qwen"
    model_config = SettingsConfigDict(env_file='.env', case_sensitive=True)


settings = Settings()