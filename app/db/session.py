from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager

from fastapi import HTTPException
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import load_env
from app.db.base import Base
from app.db.models import Role, SEED_ROLES

_engine = None
_SessionLocal = None


def database_url() -> str:
    load_env()
    url = (os.environ.get("DATABASE_URL") or "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    return url


def database_enabled() -> bool:
    """Postgres is optional for local Google-mode development."""
    load_env()
    flag = (os.environ.get("SKIP_DATABASE") or "").strip().lower()
    return flag not in {"1", "true", "yes", "on"}


def connect_timeout_seconds() -> int:
    load_env()
    raw = (os.environ.get("DB_CONNECT_TIMEOUT") or "5").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 5


def get_engine():
    global _engine, _SessionLocal
    if not database_enabled():
        raise RuntimeError("Database disabled (SKIP_DATABASE=1)")
    if _engine is None:
        timeout = connect_timeout_seconds()
        _engine = create_engine(
            database_url(),
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
            connect_args={"connect_timeout": timeout},
        )
        _SessionLocal = sessionmaker(
            bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False
        )
    return _engine


def get_session_factory():
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


def get_db() -> Generator[Session, None, None]:
    if not database_enabled():
        raise HTTPException(
            status_code=503,
            detail=(
                "Postgres is disabled (SKIP_DATABASE=1). "
                "Unset it and ensure Postgres is reachable for profile APIs."
            ),
        )
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def seed_roles(session: Session) -> None:
    for name, description in SEED_ROLES:
        existing = session.scalar(select(Role).where(Role.name == name))
        if existing is None:
            session.add(Role(name=name, description=description))


def init_db() -> None:
    """Create tables if missing and seed roles (safe for boot / local)."""
    if not database_enabled():
        return
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    with session_scope() as session:
        seed_roles(session)
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
