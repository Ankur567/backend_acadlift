"""FastAPI entrypoint. Run from backend/: uvicorn app.main:app --reload --port 8000"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import health, submissions, users
from app.core.config import cors_origins, load_env
from app.core.logging import get_logger, log_event
from app.services.jobs import ensure_worker

logger = get_logger("acadlift.main")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    load_env()
    log_event(logger, event="startup")
    from app.db.session import database_enabled, init_db

    if database_enabled():
        try:
            init_db()
            logger.info("database=connected")
        except Exception:
            logging.getLogger("acadlift.main").exception(
                "Database init failed; set SKIP_DATABASE=1 to skip Postgres locally"
            )
    else:
        logger.info("database=skipped (SKIP_DATABASE=1)")
    ensure_worker()
    yield


app = FastAPI(title="AcadLift", version="1.0.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health.router)
app.include_router(users.router)
app.include_router(submissions.router)
