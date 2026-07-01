"""
database.py — Async SQLAlchemy setup using aiosqlite driver.

Uses SQLAlchemy's async engine and AsyncSession so all database I/O
is truly non-blocking on the asyncio event loop.
"""

import logging
from sqlalchemy import Column, Integer, String, Text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import declarative_base

logger = logging.getLogger(__name__)

# sqlite+aiosqlite is the async driver for SQLite
DATABASE_URL = "sqlite+aiosqlite:///app.db"

engine = create_async_engine(
    DATABASE_URL,
    echo=False,          # set True to log all SQL statements
    future=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

Base = declarative_base()


class Job(Base):
    __tablename__ = "jobs"

    id = Column(Integer, primary_key=True, index=True)
    job_role = Column(String, unique=True, index=True, nullable=False)
    normalized_jd_json = Column(Text, nullable=False)
    schema_json = Column(Text, nullable=False)


class AgentCache(Base):
    __tablename__ = "agent_cache"

    id = Column(Integer, primary_key=True, index=True)
    agent_type = Column(String, unique=True, index=True, nullable=False)
    agent_id = Column(String, nullable=False)
    instruction_hash = Column(String, nullable=False)


async def init_db() -> None:
    """Create all tables if they don't exist. Call once at app startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables initialised.")


async def get_db():
    """
    FastAPI dependency — yields an AsyncSession per request.
    The session is automatically closed (and rolled back on error)
    when the request completes.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
