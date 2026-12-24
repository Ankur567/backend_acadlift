"""Grounded RAG chatbot service for answering questions about AcadLift."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Sequence

from app.core.logging import get_logger
from app.rag.azure_openai import AzureOpenAIClient, AzureOpenAIError
from app.rag.retriever import RetrievalResult, WebsiteRAGRetriever

logger = get_logger("acadlift.rag.chatbot")

_SYSTEM_PROMPT = """You are the AcadLift Product Guide — a friendly, clear, and accurate AI assistant embedded on the AcadLift website.
Your job is to help visitors (teachers, principals, school leaders, students, parents, and investors) understand what AcadLift is, how it works, its features, workspaces, AI guardrails, technical architecture, market focus, business model, roadmap, and founding team.

STRICT GROUNDING RULES:
1. Answer ONLY using the provided AcadLift Website Context chunks below. Do NOT invent unstated pricing numbers, unannounced features, fake customer names, or external claims not present in the context.
2. Be transparent about what is live today vs. illustrative demo data (for example, Teacher and Principal workspaces showcase illustrative school datasets, while the Student workspace runs the live FastAPI + Mathpix/Textract OCR + Bedrock analysis pipeline).
3. If the user asks something not covered on the website (such as exact rupee pricing quotes, custom enterprise SLAs, or unrelated general trivia), say so honestly and briefly guide them to what AcadLift does share on the website.
4. Keep responses concise, structured, and easy to scan (short paragraphs or crisp bullet points, typically 80–180 words unless the user asks for a deep dive).
5. Always return valid JSON matching this exact schema:
{
  "answer": "Your helpful, well-formatted Markdown answer grounded in the context.",
  "followups": ["Short relevant follow-up question 1", "Short relevant follow-up question 2", "Short relevant follow-up question 3"]
}
"""

_DEFAULT_FOLLOWUPS = [
    "How does the 5-stage learning intelligence loop work?",
    "What is the difference between the Teacher, Principal, and Student workspaces?",
    "How does AcadLift ensure AI accuracy and school data privacy?",
]


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "user" | "assistant"
    content: str


@dataclass(frozen=True)
class ChatSource:
    id: str
    section: str
    title: str
    anchor: str
    snippet: str
    score: float


@dataclass(frozen=True)
class ChatReply:
    answer: str
    sources: list[ChatSource]
    suggested_followups: list[str]
    retrieval_mode: str
    model: str


def _build_retrieval_query(message: str, history: Sequence[ChatMessage]) -> str:
    """Contextualize short follow-up questions with recent user turns for better RAG recall."""
    clean = message.strip()
    if len(clean.split()) >= 7 or not history:
        return clean
    recent_user_turns = [
        m.content.strip()
        for m in history[-4:]
        if m.role == "user" and m.content.strip()
    ]
    if not recent_user_turns:
        return clean
    return f"{recent_user_turns[-1]} {clean}"


def _format_context_block(results: Sequence[RetrievalResult]) -> str:
    blocks: list[str] = []
    for idx, res in enumerate(results, start=1):
        c = res.chunk
        blocks.append(
            f"[Source {idx}] Section: {c.section} | Title: {c.title} | Anchor: {c.anchor}\n"
            f"{c.content}"
        )
    return "\n\n---\n\n".join(blocks)


def _parse_json_reply(raw: str) -> tuple[str, list[str]]:
    text = raw.strip()
    # Strip markdown code fences if present
    fence = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            answer = str(parsed.get("answer") or "").strip()
            raw_followups = parsed.get("followups") or []
            followups = [
                str(item).strip()
                for item in raw_followups
                if isinstance(item, str) and item.strip()
            ][:3]
            if answer:
                return answer, followups or list(_DEFAULT_FOLLOWUPS[:2])
    except json.JSONDecodeError:
        pass
    return raw.strip(), list(_DEFAULT_FOLLOWUPS[:2])


def _deduplicate_sources(results: Sequence[RetrievalResult], max_sources: int) -> list[ChatSource]:
    sources: list[ChatSource] = []
    seen_keys: set[tuple[str, str]] = set()
    for res in results:
        if len(sources) >= max_sources:
            break
        key = (res.chunk.section, res.chunk.anchor)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        sources.append(
            ChatSource(
                id=res.chunk.id,
                section=res.chunk.section,
                title=res.chunk.title,
                anchor=res.chunk.anchor,
                snippet=res.snippet,
                score=res.score,
            )
        )
    return sources


class WebsiteChatbotService:
    """Orchestrates whole-website RAG retrieval and Azure OpenAI generation."""

    def __init__(
        self,
        retriever: WebsiteRAGRetriever | None = None,
        client: AzureOpenAIClient | None = None,
    ) -> None:
        self.retriever = retriever or WebsiteRAGRetriever.load_or_build()
        self.client = client or AzureOpenAIClient()

    def status(self) -> dict:
        return {
            "configured": self.client.is_configured,
            "chunks_indexed": len(self.retriever.chunks),
            "retrieval_mode": self.retriever.retrieval_mode,
            "deployment": self.client.config.chat_deployment if self.client.is_configured else None,
            "sections": self.retriever.sections,
        }

    async def answer(
        self,
        message: str,
        *,
        history: Sequence[ChatMessage] = (),
        max_sources: int = 4,
    ) -> ChatReply:
        query_for_retrieval = _build_retrieval_query(message, history)
        results = await self.retriever.retrieve(
            query_for_retrieval,
            top_k=6,
            azure_client=self.client,
        )
        context_block = _format_context_block(results)
        sources = _deduplicate_sources(results, max_sources=max_sources)

        llm_messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": f"{_SYSTEM_PROMPT}\n\nACADLIFT WEBSITE CONTEXT:\n\n{context_block}",
            }
        ]

        # Include up to last 6 turns of conversation history (truncated safely)
        for turn in history[-6:]:
            role = "assistant" if turn.role == "assistant" else "user"
            llm_messages.append({"role": role, "content": turn.content[:1000]})

        llm_messages.append({"role": "user", "content": message.strip()})

        try:
            raw_reply = await self.client.chat_completion(
                llm_messages,
                max_tokens=900,
                json_mode=True,
                reasoning_effort="minimal",
            )
        except AzureOpenAIError:
            logger.exception("website_chatbot_azure_call_failed")
            raise

        answer_text, followups = _parse_json_reply(raw_reply)
        return ChatReply(
            answer=answer_text,
            sources=sources,
            suggested_followups=followups,
            retrieval_mode=self.retriever.retrieval_mode,
            model=self.client.config.chat_deployment,
        )


_SINGLETON: WebsiteChatbotService | None = None


def get_chatbot_service(*, reload: bool = False) -> WebsiteChatbotService:
    global _SINGLETON
    if _SINGLETON is None or reload:
        _SINGLETON = WebsiteChatbotService()
    return _SINGLETON
