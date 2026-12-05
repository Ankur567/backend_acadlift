"""Logging helpers for AcadLift."""

from __future__ import annotations

import json
import logging
from typing import Any


def get_logger(name: str = "acadlift") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger,
    *,
    event: str,
    level: int = logging.INFO,
    job_id: str | None = None,
    stage: str | None = None,
    status: str | None = None,
    error_type: str | None = None,
    **extra: Any,
) -> None:
    payload: dict[str, Any] = {"event": event}
    for key, value in {
        "job_id": job_id,
        "stage": stage,
        "status": status,
        "error_type": error_type,
    }.items():
        if value is not None:
            payload[key] = value
    for key, value in extra.items():
        if value is not None:
            payload[key] = value
    logger.log(level, json.dumps(payload, ensure_ascii=False, default=str))
