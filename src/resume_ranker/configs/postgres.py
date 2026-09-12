from sqlalchemy import create_engine, Engine
from sqlalchemy.ext.asyncio import create_async_engine, AsyncEngine

from .settings import settings

_ENGINE_ARGS = {
    "pool_pre_ping": True,
    "pool_recycle": 1800,
    "pool_size": 10,
    "max_overflow": 20,
    "pool_timeout": 30,
    "pool_use_lifo": True,
    "echo": False,
}


class PostgresClient:
    def __init__(self) -> None:
        self._engine: Engine | None = None
        self._async_engine: AsyncEngine | None = None

    def get_engine(self) -> Engine:
        if self._engine is None:
            self._engine = create_engine(settings.POSTGRES_DATABASE_URL, **_ENGINE_ARGS)
        return self._engine

    def get_async_engine(self) -> AsyncEngine:
        if self._async_engine is None:
            self._async_engine = create_async_engine(settings.POSTGRES_ASYNC_DATABASE_URL, **_ENGINE_ARGS)
        return self._async_engine

    async def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
        if self._async_engine is not None:
            await self._async_engine.dispose()


pg_client = PostgresClient()