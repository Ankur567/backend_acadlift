"""Shared paths and environment loading for the AcadLift backend."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = BACKEND_ROOT / "data"
RAG_DATA_DIR = DATA_DIR / "rag"
WEBSITE_RAG_INDEX_PATH = RAG_DATA_DIR / "website_knowledge.json"
SYLLABUS_DIR = DATA_DIR / "syllabus"
OUTPUT_DIR = BACKEND_ROOT / "output"
INPUTS_DIR = BACKEND_ROOT / "inputs"
DEFAULT_SYLLABUS = SYLLABUS_DIR / "class10_physics.json"

_ENV_LOADED = False


def load_env() -> None:
    """Load backend/.env once (override=False so real env wins)."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        _ENV_LOADED = True
        return
    env_path = BACKEND_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
    _ENV_LOADED = True


def _env(name: str, default: str = "") -> str:
    load_env()
    return (os.environ.get(name) or default).strip()


def cors_origins() -> list[str]:
    raw = _env("CORS_ORIGINS", "http://localhost:3000")
    return [item.strip() for item in raw.split(",") if item.strip()]


def aws_profile() -> str:
    return _env("AWS_PROFILE", "bsm-cognito")


def aws_region() -> str:
    return _env("AWS_REGION") or _env("AWS_DEFAULT_REGION") or "ap-south-1"


def save_local_output() -> bool:
    """Persist OCR + analysis artifacts under backend/output/ (enabled by default)."""
    flag = _env("SAVE_LOCAL_OUTPUT", "1").lower()
    return flag not in {"0", "false", "no", "off"}


def azure_openai_api_key() -> str:
    return _env("AZURE_OPENAI_API_KEY")


def azure_openai_endpoint() -> str:
    return _env("AZURE_OPENAI_ENDPOINT").rstrip("/")


def azure_openai_chat_deployment() -> str:
    return _env("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5-mini")


def azure_openai_embedding_deployment() -> str:
    return _env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")


def azure_openai_api_version() -> str:
    return _env("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
