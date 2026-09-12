"""Postgres + pgvector store for resumes.

All resume persistence (schema, insert, dedup, similarity search, management)
goes through :class:`VectorStore`. Embeddings are bound as pgvector literals
(``[v1,v2,...]``) and cast to ``vector`` in SQL, so no driver registration is
needed.
"""

from pathlib import Path
from typing import Any, TypedDict

from sqlalchemy import text

from resume_ranker.configs import pg_client, settings


class ResumeRecord(TypedDict):
    storage_key: str
    original_name: str
    content_hash: str
    candidate_name: str | None
    location: str | None
    current_title: str | None
    years_experience: float | None
    education_level: str | None
    skills: list[str]
    content: str
    embedding: list[float]


class SearchResult(TypedDict):
    id: int
    storage_key: str
    original_name: str
    candidate_name: str | None
    current_title: str | None
    location: str | None
    years_experience: float | None
    education_level: str | None
    skills: list[str]
    content: str
    score: float  # cosine similarity in [0, 1], higher is better


_INSERT_SQL = text(
    """
    INSERT INTO resumes (
        storage_key, original_name, content_hash, candidate_name, location,
        current_title, years_experience, education_level, skills, content, embedding
    ) VALUES (
        :storage_key, :original_name, :content_hash, :candidate_name, :location,
        :current_title, :years_experience, :education_level, :skills, :content,
        CAST(:embedding AS vector)
    )
    ON CONFLICT (content_hash) DO NOTHING
    RETURNING id
    """
)

_EXISTS_SQL = text("SELECT 1 FROM resumes WHERE content_hash = :content_hash LIMIT 1")
_COUNT_SQL = text("SELECT count(*) FROM resumes")
_DELETE_SQL = text("DELETE FROM resumes WHERE id = :id")


def _vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in embedding) + "]"


class VectorStore:
    def __init__(self) -> None:
        self._engine = pg_client.get_engine()

    # --- schema / management -------------------------------------------------
    def init_schema(self, sql_path: Path | None = None) -> None:
        """Apply sql/resumes.sql (idempotent): table, indexes, trigger."""
        sql_path = sql_path or settings.BASE_DIR / "sql" / "resumes.sql"
        ddl = Path(sql_path).read_text()
        with self._engine.begin() as conn:
            conn.execute(text(ddl))

    def count(self) -> int:
        with self._engine.connect() as conn:
            return int(conn.execute(_COUNT_SQL).scalar_one())

    def delete(self, resume_id: int) -> None:
        with self._engine.begin() as conn:
            conn.execute(_DELETE_SQL, {"id": resume_id})

    def exists_by_hash(self, content_hash: str) -> bool:
        with self._engine.connect() as conn:
            return conn.execute(_EXISTS_SQL, {"content_hash": content_hash}).first() is not None

    # --- write ---------------------------------------------------------------
    def add(self, record: ResumeRecord) -> int | None:
        """Insert a resume, skipping duplicates by content_hash.

        Returns the new row id, or None if it already existed.
        """
        params: dict[str, Any] = dict(record)
        params["embedding"] = _vector_literal(record["embedding"])
        with self._engine.begin() as conn:
            row = conn.execute(_INSERT_SQL, params).first()
        return int(row[0]) if row else None

    # --- read ----------------------------------------------------------------
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        *,
        skills: list[str] | None = None,
        min_years_experience: float | None = None,
        education_level: str | None = None,
        location: str | None = None,
    ) -> list[SearchResult]:
        """Cosine-similarity search with optional metadata filters."""
        params: dict[str, Any] = {
            "query": _vector_literal(query_embedding),
            "top_k": top_k,
        }
        where: list[str] = []
        if skills:
            where.append("skills @> CAST(:skills AS text[])")
            params["skills"] = skills
        if min_years_experience is not None:
            where.append("years_experience >= :min_years")
            params["min_years"] = min_years_experience
        if education_level is not None:
            where.append("education_level = :education_level")
            params["education_level"] = education_level
        if location is not None:
            where.append("location = :location")
            params["location"] = location

        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        sql = text(
            f"""
            SELECT id, storage_key, original_name, candidate_name, current_title,
                   location, years_experience, education_level, skills, content,
                   1 - (embedding <=> CAST(:query AS vector)) AS score
            FROM resumes
            {where_sql}
            ORDER BY embedding <=> CAST(:query AS vector)
            LIMIT :top_k
            """
        )
        with self._engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().all()
        return [SearchResult(**dict(row)) for row in rows]


vector_store = VectorStore()