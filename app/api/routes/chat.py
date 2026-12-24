"""Public product Q&A chatbot routes powered by whole-website RAG + Azure OpenAI."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.core.logging import get_logger
from app.rag.azure_openai import AzureOpenAIError
from app.rag.chatbot import ChatMessage, get_chatbot_service

logger = get_logger("acadlift.api.chat")

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

# Lightweight sliding-window rate limiter (30 requests / 60s per client IP)
_RATE_WINDOW_SEC = 60.0
_RATE_MAX_REQUESTS = 30
_REQUEST_LOG: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(client_key: str) -> None:
    now = time.monotonic()
    bucket = _REQUEST_LOG[client_key]
    cutoff = now - _RATE_WINDOW_SEC
    while bucket and bucket[0] < cutoff:
        bucket.popleft()
    if len(bucket) >= _RATE_MAX_REQUESTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many chat requests. Please wait a moment and try again.",
        )
    bucket.append(now)


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1200)
    history: list[ChatHistoryItem] = Field(default_factory=list, max_length=12)
    max_sources: int = Field(default=4, ge=1, le=6)


class ChatSourceOut(BaseModel):
    id: str
    section: str
    title: str
    anchor: str
    snippet: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[ChatSourceOut]
    suggested_followups: list[str]
    retrieval_mode: str
    model: str


class ChatStatusResponse(BaseModel):
    configured: bool
    chunks_indexed: int
    retrieval_mode: str
    deployment: str | None
    sections: list[str]


@router.get("/status", response_model=ChatStatusResponse)
def chat_status() -> ChatStatusResponse:
    service = get_chatbot_service()
    return ChatStatusResponse(**service.status())


@router.post("", response_model=ChatResponse)
async def chat_ask(payload: ChatRequest, request: Request) -> ChatResponse:
    _check_rate_limit(_client_key(request))

    message = payload.message.strip()
    if not message:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Message cannot be blank.",
        )

    service = get_chatbot_service()
    if not service.client.is_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Product chatbot is not configured on the backend (missing Azure OpenAI credentials).",
        )

    history = [ChatMessage(role=item.role, content=item.content) for item in payload.history]
    try:
        reply = await service.answer(
            message,
            history=history,
            max_sources=payload.max_sources,
        )
    except AzureOpenAIError as exc:
        logger.warning("chat_ask_failed error=%s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI assistant could not reach Azure OpenAI right now. Please try again in a moment.",
        ) from exc

    return ChatResponse(
        answer=reply.answer,
        sources=[
            ChatSourceOut(
                id=s.id,
                section=s.section,
                title=s.title,
                anchor=s.anchor,
                snippet=s.snippet,
                score=s.score,
            )
            for s in reply.sources
        ],
        suggested_followups=reply.suggested_followups,
        retrieval_mode=reply.retrieval_mode,
        model=reply.model,
    )
