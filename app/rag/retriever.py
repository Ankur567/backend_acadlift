"""Hybrid website RAG retriever (BM25 + phrase overlap + optional dense vector RRF)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.core.config import WEBSITE_RAG_INDEX_PATH
from app.rag.azure_openai import AzureOpenAIClient, AzureOpenAIError
from app.rag.extractor import WebsiteChunk, build_and_save_website_index

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "get", "give", "had",
        "has", "have", "he", "her", "here", "him", "his", "how", "i", "if", "in",
        "into", "is", "it", "its", "just", "me", "more", "my", "no", "not", "of",
        "on", "or", "our", "out", "please", "she", "should", "so", "some", "tell",
        "than", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "to", "us", "very", "was", "we", "were", "what", "when", "where",
        "which", "who", "why", "will", "with", "would", "you", "your", "about",
    }
)

# Lightweight domain query expansion so visitor terminology hits exact website copy.
_DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "price": ("saas", "pricing", "subscription", "annual", "per-student", "b2b", "pilot"),
    "pricing": ("saas", "subscription", "annual", "per-student", "b2b", "pilot"),
    "cost": ("saas", "subscription", "annual", "per-student", "b2b", "unit-economics"),
    "subscription": ("saas", "annual", "b2b", "per-student", "pilot"),
    "founder": ("founders", "ankur", "manna", "alok", "guha", "team"),
    "founders": ("ankur", "manna", "alok", "guha", "team", "jadavpur", "omnirises"),
    "ceo": ("founders", "ankur", "alok", "team"),
    "team": ("founders", "ankur", "manna", "alok", "guha"),
    "creator": ("founders", "ankur", "alok", "built"),
    "competitor": ("competitors", "smartail", "deepgrade", "assessprep", "asset", "wins"),
    "competitors": ("smartail", "deepgrade", "assessprep", "asset", "competitive", "wins"),
    "compare": ("competitors", "smartail", "deepgrade", "assessprep", "asset"),
    "vs": ("competitors", "smartail", "deepgrade", "assessprep", "asset"),
    "alternative": ("competitors", "smartail", "deepgrade", "assessprep", "asset"),
    "security": ("rbac", "tenant", "isolated", "cognito", "encrypted", "privacy", "trust"),
    "privacy": ("tenant", "isolated", "rbac", "encrypted", "cognito", "trust"),
    "safe": ("trust", "guardrails", "explainable", "uncertain", "human", "rbac"),
    "safety": ("trust", "guardrails", "explainable", "uncertain", "human", "rbac"),
    "tech": ("architecture", "aws", "fastapi", "nextjs", "textract", "mathpix", "bedrock", "s3"),
    "stack": ("architecture", "aws", "fastapi", "nextjs", "textract", "mathpix", "bedrock", "s3"),
    "technology": ("architecture", "aws", "fastapi", "mathpix", "textract", "bedrock", "s3"),
    "ai": ("llm", "bedrock", "ocr", "mathpix", "explainable", "uncertain", "evidence"),
    "model": ("llm", "bedrock", "saas", "business", "subscription"),
    "upload": ("pdf", "images", "photos", "40", "25", "student", "separate", "combined"),
    "format": ("pdf", "png", "jpeg", "webp", "txt", "md", "upload"),
    "formats": ("pdf", "png", "jpeg", "webp", "txt", "md", "upload"),
    "file": ("pdf", "png", "jpeg", "webp", "txt", "md", "25", "upload"),
    "files": ("pdf", "png", "jpeg", "webp", "txt", "md", "25", "upload"),
    "photo": ("photos", "images", "40", "handwritten", "upload", "scan"),
    "photos": ("images", "40", "handwritten", "upload", "scan"),
    "board": ("cbse", "icse", "ncert", "syllabus", "classes"),
    "boards": ("cbse", "icse", "ncert", "syllabus", "classes"),
    "grade": ("classes", "5-10", "cbse", "icse", "grading"),
    "grades": ("classes", "5-10", "cbse", "icse", "grading"),
    "subject": ("physics", "chemistry", "biology", "mathematics", "science", "math"),
    "subjects": ("physics", "chemistry", "biology", "mathematics", "science", "math"),
    "parent": ("printable", "reports", "briefs", "student", "meeting"),
    "parents": ("printable", "reports", "briefs", "student", "meeting"),
    "demo": ("teacher", "principal", "student", "mock", "live", "transparency"),
    "live": ("student", "fastapi", "ocr", "pipeline", "demo", "today"),
    "roadmap": ("next", "90", "days", "live", "today", "pilots"),
    "market": ("india", "udise", "lakh", "crore", "schools", "beachhead", "wedge"),
    "signup": ("account", "email", "mobile", "phone", "onboarding", "cognito"),
    "login": ("account", "email", "mobile", "cognito", "sign"),
    "handwriting": ("handwritten", "ocr", "textract", "mathpix", "latex", "scan"),
    "math": ("mathematics", "latex", "mathpix", "equations", "steps", "units"),
    "diagram": ("diagrams", "ray", "force", "arrows", "labels", "multimodal"),
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+-][a-z0-9]+)?")


def _stem(token: str) -> str:
    if len(token) <= 3:
        return token
    for suffix in ("ings", "ing", "tion", "ions", "ment", "ness", "ies", "es", "ed", "ly", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, include_stems: bool = True) -> list[str]:
    raw_tokens = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        out.append(tok)
        if include_stems:
            stemmed = _stem(tok)
            if stemmed != tok:
                out.append(stemmed)
    return out


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class RetrievalResult:
    chunk: WebsiteChunk
    score: float
    snippet: str


class WebsiteRAGRetriever:
    """In-memory hybrid BM25 + optional vector retriever over the whole website corpus."""

    def __init__(
        self,
        chunks: list[WebsiteChunk],
        *,
        embedding_model: str | None = None,
    ) -> None:
        self.chunks = chunks
        self.embedding_model = embedding_model
        self._has_chunk_embeddings = bool(chunks) and all(
            isinstance(c.embedding, list) and len(c.embedding) > 0 for c in chunks
        )

        # Precompute weighted BM25 document term frequencies
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_bigrams: list[set[tuple[str, str]]] = []
        df: Counter[str] = Counter()

        for chunk in chunks:
            # Weight titles, section headers, and curated keywords higher than body text
            weighted_tokens = (
                tokenize(chunk.title) * 3
                + tokenize(chunk.section) * 2
                + tokenize(" ".join(chunk.keywords)) * 2
                + tokenize(chunk.content)
            )
            tf = Counter(weighted_tokens)
            self._doc_tfs.append(tf)
            self._doc_lengths.append(sum(tf.values()) or 1)
            self._doc_bigrams.append(_bigrams(tokenize(f"{chunk.title} {chunk.content}", include_stems=False)))
            for term in tf:
                df[term] += 1

        self._df = df
        self._num_docs = len(chunks)
        self._avg_dl = (sum(self._doc_lengths) / self._num_docs) if self._num_docs else 1.0

    @property
    def retrieval_mode(self) -> str:
        return "hybrid_bm25_vector" if self._has_chunk_embeddings else "bm25_lexical"

    @property
    def sections(self) -> list[str]:
        return sorted({c.section for c in self.chunks})

    @classmethod
    def load_or_build(cls, index_path: Path | None = None) -> "WebsiteRAGRetriever":
        path = index_path or WEBSITE_RAG_INDEX_PATH
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
        else:
            payload = build_and_save_website_index(output_path=path)

        chunks = [
            WebsiteChunk(
                id=row["id"],
                section=row["section"],
                title=row["title"],
                anchor=row["anchor"],
                source_file=row["source_file"],
                keywords=list(row.get("keywords") or []),
                content=row["content"],
                embedding=row.get("embedding"),
            )
            for row in (payload.get("chunks") or [])
        ]
        return cls(chunks, embedding_model=payload.get("embedding_model"))

    def _bm25_scores(self, query: str) -> list[float]:
        if not self.chunks:
            return []

        base_tokens = tokenize(query, include_stems=False)
        stemmed_tokens = tokenize(query, include_stems=True)
        expanded: list[str] = []
        for tok in base_tokens:
            if tok in _DOMAIN_SYNONYMS:
                for syn in _DOMAIN_SYNONYMS[tok]:
                    expanded.extend(tokenize(syn, include_stems=True))

        query_bigrams = _bigrams(base_tokens)
        k1 = 1.4
        b = 0.72
        scores: list[float] = []

        for idx in range(self._num_docs):
            tf = self._doc_tfs[idx]
            dl = self._doc_lengths[idx]
            score = 0.0

            # Primary query terms (full weight)
            for term in set(stemmed_tokens):
                freq = tf.get(term, 0)
                if not freq:
                    continue
                n_qi = self._df.get(term, 0)
                idf = math.log((self._num_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / self._avg_dl))
                score += idf * ((freq * (k1 + 1.0)) / denom)

            # Expanded synonyms (moderate weight so direct matches always win)
            for term in set(expanded) - set(stemmed_tokens):
                freq = tf.get(term, 0)
                if not freq:
                    continue
                n_qi = self._df.get(term, 0)
                idf = math.log((self._num_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / self._avg_dl))
                score += 0.45 * idf * ((freq * (k1 + 1.0)) / denom)

            # Phrase bigram bonus
            if query_bigrams:
                overlap = len(query_bigrams & self._doc_bigrams[idx])
                if overlap:
                    score += overlap * 1.35

            scores.append(score)

        return scores

    def _make_snippet(self, chunk: WebsiteChunk, query: str, max_len: int = 210) -> str:
        query_terms = set(tokenize(query, include_stems=False))
        lines = [line.strip() for line in chunk.content.splitlines() if line.strip()]
        best_line = lines[0] if lines else chunk.content
        best_hits = -1
        for line in lines:
            line_tokens = set(tokenize(line, include_stems=False))
            hits = len(query_terms & line_tokens)
            if hits > best_hits:
                best_hits = hits
                best_line = line
        if len(best_line) > max_len:
            return best_line[: max_len - 1].rstrip() + "…"
        return best_line

    def retrieve_sync(self, query: str, *, top_k: int = 6) -> list[RetrievalResult]:
        if not self.chunks:
            return []
        bm25 = self._bm25_scores(query)
        ranked = sorted(range(self._num_docs), key=lambda i: bm25[i], reverse=True)

        # If query is very broad (e.g. "hi" or "what is this"), ensure overview chunks are included
        if not bm25 or bm25[ranked[0]] <= 0.0:
            overview_indices = [
                i for i, c in enumerate(self.chunks)
                if c.section in {"Product Overview", "How It Works (5-Stage Loop)", "Workspaces"}
            ]
            chosen = (overview_indices + ranked)[:top_k]
            return [
                RetrievalResult(
                    chunk=self.chunks[i],
                    score=round(bm25[i], 4),
                    snippet=self._make_snippet(self.chunks[i], query),
                )
                for i in chosen
            ]

        selected: list[int] = []
        section_counts: Counter[str] = Counter()
        # Keep diversity across sections while prioritizing top-scoring matches
        for i in ranked:
            if len(selected) >= top_k:
                break
            if bm25[i] <= 0.0 and len(selected) >= 3:
                break
            sec = self.chunks[i].section
            if section_counts[sec] >= 3 and len(selected) < top_k - 1:
                continue
            selected.append(i)
            section_counts[sec] += 1

        return [
            RetrievalResult(
                chunk=self.chunks[i],
                score=round(bm25[i], 4),
                snippet=self._make_snippet(self.chunks[i], query),
            )
            for i in selected
        ]

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 6,
        azure_client: AzureOpenAIClient | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve top website chunks using BM25 + optional Azure OpenAI embeddings RRF."""
        if not self.chunks:
            return []

        bm25 = self._bm25_scores(query)
        bm25_ranked = sorted(range(self._num_docs), key=lambda i: bm25[i], reverse=True)

        # Upgrade to Reciprocal Rank Fusion when both chunk embeddings and deployment exist
        if self._has_chunk_embeddings and azure_client and azure_client.has_embeddings:
            try:
                q_vecs = await azure_client.create_embeddings([query])
                if q_vecs:
                    q_vec = q_vecs[0]
                    vec_scores = [
                        _cosine_similarity(q_vec, self.chunks[i].embedding or [])
                        for i in range(self._num_docs)
                    ]
                    vec_ranked = sorted(range(self._num_docs), key=lambda i: vec_scores[i], reverse=True)
                    rrf: dict[int, float] = {}
                    for rank, idx in enumerate(bm25_ranked):
                        if bm25[idx] > 0:
                            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + rank + 1)
                    for rank, idx in enumerate(vec_ranked):
                        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + rank + 1)
                    fused = sorted(rrf.keys(), key=lambda i: rrf[i], reverse=True)[:top_k]
                    return [
                        RetrievalResult(
                            chunk=self.chunks[i],
                            score=round(rrf[i], 5),
                            snippet=self._make_snippet(self.chunks[i], query),
                        )
                        for i in fused
                    ]
            except AzureOpenAIError:
                # Gracefully fall back to lexical BM25 retrieval
                pass

        return self.retrieve_sync(query, top_k=top_k)
