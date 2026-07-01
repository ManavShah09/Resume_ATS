"""
chroma_store.py

Manages ChromaDB vector store for JD semantic embeddings.
- One ChromaDB collection per job_role (slugified collection name)
- Embeddings use AsyncAzureOpenAI (truly non-blocking)
- ChromaDB disk operations are wrapped in anyio thread pool (sync library)
- Startup ingestion: reads all existing Job rows from SQLite → upserts into Chroma
"""

import json
import logging
import os
import re
import time
from functools import partial
from typing import Any, Dict

import anyio
import chromadb
from dotenv import load_dotenv
from openai import AsyncAzureOpenAI

from scoring_config import CHROMA_PERSIST_DIR

load_dotenv()

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Azure OpenAI ASYNC embedding client (module-level singleton)
# ─────────────────────────────────────────────────────────────
_AZURE_ENDPOINT   = os.getenv("AZURE_OPENAI_ENDPOINT", "")
_AZURE_API_KEY    = os.getenv("AZURE_OPENAI_API_KEY", "")
_AZURE_API_VER    = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
_EMBEDDING_DEPLOY = os.getenv("EMBEDDING_DEPLOYMENT_NAME", "text-embedding-3-small")

logger.debug(
    "Azure OpenAI config | endpoint=%s deployment=%s api_version=%s",
    _AZURE_ENDPOINT, _EMBEDDING_DEPLOY, _AZURE_API_VER,
)

# AsyncAzureOpenAI — embedding calls are awaitable, don't block the event loop
_async_embedding_client = AsyncAzureOpenAI(
    azure_endpoint=_AZURE_ENDPOINT,
    api_key=_AZURE_API_KEY,
    api_version=_AZURE_API_VER,
)

# ─────────────────────────────────────────────────────────────
# ChromaDB persistent client (sync — disk I/O wrapped in threads)
# ─────────────────────────────────────────────────────────────
logger.info("Initializing ChromaDB persistent client at '%s'", CHROMA_PERSIST_DIR)
_chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
logger.info("ChromaDB client ready.")


# ─────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────

def _slug(job_role: str) -> str:
    """Convert job_role to a valid ChromaDB collection name (3–63 chars)."""
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", job_role.strip().lower())
    slug = re.sub(r"_+", "_", slug).strip("_")
    slug = slug[:63]
    if len(slug) < 3:
        slug = slug.ljust(3, "_")
    logger.debug("Slugified job_role '%s' → collection '%s'", job_role, slug)
    return slug


def _flatten_json(normalized_json: Dict[str, Any]) -> str:
    """
    Flatten ALL keys of a normalized JSON dict into a single embedding-ready string.
    """
    parts = []
    for key, val in normalized_json.items():
        if val is None:
            continue
        if isinstance(val, list):
            text = " ".join(str(v) for v in val if v)
        elif isinstance(val, dict):
            text = " ".join(str(v) for v in val.values() if v)
        else:
            text = str(val)
        if text.strip():
            parts.append(f"{key}: {text.strip()}")

    result = "\n".join(parts)
    logger.debug(
        "Flattened JSON to %d chars across %d non-empty fields",
        len(result), len(parts),
    )
    return result


async def _embed(text: str) -> list:
    """
    Call Azure OpenAI AsyncAzureOpenAI embedding API.
    Truly async — does not block the event loop.
    """
    char_count = len(text)
    logger.debug("Requesting embedding for text of %d chars", char_count)
    t0 = time.perf_counter()

    response = await _async_embedding_client.embeddings.create(
        input=text,
        model=_EMBEDDING_DEPLOY,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    vector = response.data[0].embedding
    logger.info(
        "Embedding generated | deployment=%s dim=%d latency=%.1fms",
        _EMBEDDING_DEPLOY, len(vector), elapsed_ms,
    )
    return vector


def _get_or_create_collection(job_role: str):
    """Return (or create) a ChromaDB collection. Sync — call via run_sync."""
    collection_name = _slug(job_role)
    logger.debug("Fetching/creating ChromaDB collection '%s'", collection_name)
    collection = _chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    logger.debug(
        "Collection '%s' ready | doc count=%d", collection_name, collection.count()
    )
    return collection


def _chroma_upsert(job_role: str, embedding: list, text: str) -> None:
    """Perform the ChromaDB upsert synchronously. Wrapped in a thread from callers."""
    collection = _get_or_create_collection(job_role)
    collection.upsert(
        ids=["jd"],
        embeddings=[embedding],
        documents=[text],
        metadatas=[{"job_role": job_role}],
    )
    logger.info(
        "ChromaDB upsert SUCCESS | job_role='%s' collection='%s'",
        job_role, _slug(job_role),
    )


def _chroma_query(job_role: str, embedding: list) -> float:
    """Perform the ChromaDB cosine query synchronously. Wrapped in a thread from callers."""
    collection = _get_or_create_collection(job_role)
    doc_count = collection.count()

    if doc_count == 0:
        logger.warning(
            "No JD found in ChromaDB for job_role='%s' — returning 0.", job_role
        )
        return 0.0

    t0 = time.perf_counter()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=1,
        include=["distances"],
    )
    query_ms = (time.perf_counter() - t0) * 1000

    distance = results["distances"][0][0]
    similarity = max(0.0, 1.0 - distance)
    score = round(similarity * 100, 2)

    logger.info(
        "Semantic similarity | job_role='%s' distance=%.4f score=%.2f latency=%.1fms",
        job_role, distance, score, query_ms,
    )
    return score


# ─────────────────────────────────────────────────────────────
# Public async API
# ─────────────────────────────────────────────────────────────

async def upsert_jd(job_role: str, normalized_jd: Dict[str, Any]) -> None:
    """
    Async: Embed the normalized JD and upsert into the job_role's ChromaDB collection.
    - Embedding call is truly async (AsyncAzureOpenAI).
    - ChromaDB disk write is thread-wrapped.
    """
    logger.info("Upserting JD embedding | job_role='%s'", job_role)
    try:
        text = _flatten_json(normalized_jd)
        embedding = await _embed(text)               # async — no blocking
        await anyio.to_thread.run_sync(              # ChromaDB disk write → thread
            partial(_chroma_upsert, job_role, embedding, text)
        )
    except Exception as exc:
        logger.error(
            "ChromaDB upsert FAILED | job_role='%s' error=%s", job_role, exc,
            exc_info=True,
        )
        raise


async def query_similarity(job_role: str, normalized_resume: Dict[str, Any]) -> float:
    """
    Async: Embed the resume and compute cosine similarity against the stored JD.
    Returns a score in [0, 100]. Returns 0.0 gracefully on any failure.
    """
    logger.info("Querying semantic similarity | job_role='%s'", job_role)
    try:
        text = _flatten_json(normalized_resume)
        embedding = await _embed(text)               # async — no blocking
        score = await anyio.to_thread.run_sync(      # ChromaDB disk read → thread
            partial(_chroma_query, job_role, embedding)
        )
        return score
    except Exception as exc:
        logger.error(
            "ChromaDB query FAILED | job_role='%s' error=%s", job_role, exc,
            exc_info=True,
        )
        return 0.0


# ─────────────────────────────────────────────────────────────
# Startup ingestion: load all existing Job rows from SQLite
# ─────────────────────────────────────────────────────────────

async def ingest_existing_jobs_from_db() -> int:
    """
    Async: one-time ingestion at app startup.
    Reads every Job row from SQLite and upserts JD embeddings into ChromaDB.

    Returns the number of jobs successfully ingested.
    """
    from sqlalchemy import select as sa_select
    from database import AsyncSessionLocal, Job as JobModel

    logger.info("Starting bulk ingestion from SQLite → ChromaDB...")
    ingested = 0
    skipped = 0
    t_start = time.perf_counter()

    async with AsyncSessionLocal() as db:
        result = await db.execute(sa_select(JobModel))
        jobs = result.scalars().all()
        total = len(jobs)
        logger.info("Found %d job(s) in SQLite to process.", total)

        for idx, job in enumerate(jobs, start=1):
            logger.debug("Processing job %d/%d | job_role='%s'", idx, total, job.job_role)

            if not job.normalized_jd_json:
                logger.warning("Skipping job_role='%s' — normalized_jd_json is empty.", job.job_role)
                skipped += 1
                continue

            try:
                normalized_jd = json.loads(job.normalized_jd_json)
                await upsert_jd(job.job_role, normalized_jd)
                ingested += 1
                logger.info("Ingested [%d/%d] job_role='%s'", idx, total, job.job_role)
            except Exception as exc:
                logger.error(
                    "Failed to ingest job_role='%s' [%d/%d]: %s",
                    job.job_role, idx, total, exc, exc_info=True,
                )
                skipped += 1

    elapsed_s = time.perf_counter() - t_start
    logger.info(
        "Bulk ingestion complete | ingested=%d skipped=%d total=%d elapsed=%.2fs",
        ingested, skipped, ingested + skipped, elapsed_s,
    )
    return ingested
