import hashlib
import logging
from pathlib import Path

from openai import OpenAI

from resume_ranker.configs import settings
from resume_ranker.embeddings import SentenceTransformerEmbedding
from resume_ranker.vector_store import ResumeRecord, VectorStore

from .resume_loader import extract_content
from .resume_rewriter import ResumeProfile, render_profile, rewrite_resume
from .resume_storage import MinioClient

logger = logging.getLogger(__name__)

# Suffixes docling can handle (PDF, DOCX, images).
_SUPPORTED_SUFFIXES = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"}


def _skills(profile: ResumeProfile) -> list[str]:
    """Normalized, deduplicated skills for the GIN-indexed `skills` column."""
    seen: dict[str, None] = {}
    for item in [*profile.core_skills, *profile.tools]:
        key = item.strip().lower()
        if key:
            seen.setdefault(key, None)
    return list(seen)


class ResumeIngestor:
    def __init__(self) -> None:
        self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.minio_client = MinioClient()
        self.embedding = SentenceTransformerEmbedding()
        self.store = VectorStore()

    def _resolve_paths(self, resumes: Path | str | list[Path | str]) -> list[Path]:
        raw = resumes if isinstance(resumes, list) else [resumes]
        paths: list[Path] = []
        for item in raw:
            p = Path(item)
            if p.is_dir():
                paths.extend(
                    f for f in sorted(p.rglob("*")) if f.suffix.lower() in _SUPPORTED_SUFFIXES
                )
            else:
                paths.append(p)
        return paths

    def ingest(self, resumes: Path | str | list[Path | str]) -> list[int]:
        """Ingest one or more resumes (files or directories).

        Returns the ids of newly inserted rows. Duplicates (by content hash) and
        files that fail extraction/rewrite are skipped.
        """
        self.minio_client.ensure_bucket()

        # Stage 1: per-file work (extract + rewrite), collecting what needs embedding.
        staged: list[tuple[Path, bytes, str, ResumeProfile, str]] = []
        seen_hashes: set[str] = set()

        for path in self._resolve_paths(resumes):
            try:
                file_bytes = path.read_bytes()
            except OSError as e:
                logger.warning("Cannot read %s: %s", path, e)
                continue

            content_hash = hashlib.sha256(file_bytes).hexdigest()
            if content_hash in seen_hashes or self.store.exists_by_hash(content_hash):
                logger.info("Skipping duplicate resume: %s", path.name)
                continue
            seen_hashes.add(content_hash)

            try:
                markdown = extract_content(path)
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to extract %s: %s", path.name, e)
                continue

            profile = rewrite_resume(markdown, self.openai_client, settings.OPENAI_MODEL)
            if profile is None:
                logger.warning("Skipping %s: rewrite produced no profile", path.name)
                continue

            staged.append((path, file_bytes, content_hash, profile, render_profile(profile)))

        if not staged:
            logger.info("No new resumes to ingest")
            return []

        # Stage 2: batch-embed the rendered search texts.
        texts = [search_text for *_, search_text in staged]
        embeddings = self.embedding.embed_document(texts)
        if not isinstance(embeddings[0], list):  # single-input guard
            embeddings = [embeddings]  # type: ignore[list-item]

        # Stage 3: upload to MinIO and persist.
        inserted: list[int] = []
        for (path, file_bytes, content_hash, profile, search_text), embedding in zip(
            staged, embeddings
        ):
            upload = self.minio_client.upload(file_bytes, path.name)
            record: ResumeRecord = {
                "storage_key": upload["storage_key"],
                "original_name": path.name,
                "content_hash": content_hash,
                "candidate_name": profile.name,
                "location": profile.location,
                "current_title": profile.current_title,
                "years_experience": profile.years_experience,
                "education_level": profile.education_level,
                "skills": _skills(profile),
                "content": search_text,
                "embedding": embedding,  # type: ignore[typeddict-item]
            }
            row_id = self.store.add(record)
            if row_id is not None:
                inserted.append(row_id)
                logger.info("Ingested %s -> id=%s", path.name, row_id)

        return inserted