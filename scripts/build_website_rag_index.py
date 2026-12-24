#!/usr/bin/env python3
"""Rebuild backend/data/rag/website_knowledge.json from the frontend website source.

Usage:
    cd backend
    ./acadvenv/bin/python scripts/build_website_rag_index.py
    ./acadvenv/bin/python scripts/build_website_rag_index.py --with-embeddings
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import WEBSITE_RAG_INDEX_PATH, load_env  # noqa: E402
from app.rag.azure_openai import AzureOpenAIClient  # noqa: E402
from app.rag.extractor import build_and_save_website_index, extract_website_chunks  # noqa: E402


async def _compute_embeddings(chunks) -> tuple[dict[str, list[float]] | None, str | None]:
    client = AzureOpenAIClient()
    if not client.has_embeddings:
        print("AZURE_OPENAI_EMBEDDING_DEPLOYMENT is not set; building BM25-only index.")
        return None, None
    texts = [f"{c.section} — {c.title}\n{c.content}" for c in chunks]
    vectors = await client.create_embeddings(texts)
    return {c.id: vec for c, vec in zip(chunks, vectors, strict=True)}, client.config.embedding_deployment


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the AcadLift website RAG knowledge index.")
    parser.add_argument(
        "--with-embeddings",
        action="store_true",
        help="Also generate Azure OpenAI embeddings if AZURE_OPENAI_EMBEDDING_DEPLOYMENT is set.",
    )
    args = parser.parse_args()

    load_env()
    embeddings_by_id = None
    embedding_model = None
    if args.with_embeddings:
        chunks = extract_website_chunks()
        embeddings_by_id, embedding_model = asyncio.run(_compute_embeddings(chunks))

    payload = build_and_save_website_index(
        output_path=WEBSITE_RAG_INDEX_PATH,
        embeddings_by_id=embeddings_by_id,
        embedding_model=embedding_model,
    )
    print(f"Wrote {payload['chunk_count']} chunks across {len(payload['sections'])} sections -> {WEBSITE_RAG_INDEX_PATH}")
    for section in payload["sections"]:
        count = sum(1 for c in payload["chunks"] if c["section"] == section)
        print(f"  - {section}: {count} chunk(s)")


if __name__ == "__main__":
    main()
