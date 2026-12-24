"""Unit tests for the AcadLift website RAG extractor, retriever, and chat API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.routes import chat as chat_route
from app.main import app
from app.rag.azure_openai import AzureOpenAIClient, AzureOpenAIConfig
from app.rag.chatbot import ChatMessage, WebsiteChatbotService
from app.rag.extractor import extract_website_chunks
from app.rag.retriever import WebsiteRAGRetriever


def test_extractor_covers_all_core_website_sections() -> None:
    chunks = extract_website_chunks()
    assert len(chunks) >= 15

    sections = {c.section for c in chunks}
    for expected in (
        "Product Overview",
        "Product Features",
        "How It Works (5-Stage Loop)",
        "Workspaces",
        "AI Safety & Trust",
        "Technical Architecture",
        "Market & Go-To-Market",
        "Competitive Positioning & Roadmap",
        "Founding Team",
    ):
        assert expected in sections, f"Missing expected section: {expected}"

    combined = "\n".join(c.content for c in chunks)
    assert "Ankur Manna" in combined
    assert "Alok Guha" in combined
    assert "14.71 Lakh" in combined
    assert "Smartail DeepGrade" in combined
    assert "Mathpix" in combined


def test_retriever_ranks_relevant_chunks_for_visitor_queries() -> None:
    retriever = WebsiteRAGRetriever.load_or_build()

    cases = [
        ("Who founded AcadLift?", "Founding Team", "Ankur Manna"),
        ("What tech stack and AWS services does AcadLift use?", "Technical Architecture", "FastAPI"),
        ("How is AcadLift different from Smartail DeepGrade or AssessPrep?", "Competitive Positioning & Roadmap", "AssessPrep"),
        ("What file formats and sizes can I upload?", "Live Student Pipeline", "25 MB"),
        ("How is school data kept private and secure?", "AI Safety & Trust", "Tenant-Isolated"),
        ("What is the pricing and business model for schools?", "Market & Go-To-Market", "SaaS"),
    ]

    for query, expected_section, expected_phrase in cases:
        results = retriever.retrieve_sync(query, top_k=4)
        assert results, f"No results returned for query: {query}"
        top_sections = [r.chunk.section for r in results]
        top_text = "\n".join(r.chunk.content for r in results)
        assert expected_section in top_sections, f"Expected {expected_section} in {top_sections} for {query!r}"
        assert expected_phrase in top_text, f"Expected {expected_phrase!r} in retrieved text for {query!r}"


class _StubAzureClient(AzureOpenAIClient):
    def __init__(self) -> None:
        super().__init__(
            AzureOpenAIConfig(
                endpoint="https://example.openai.azure.com",
                api_key="test-key",
                chat_deployment="gpt-5-mini",
                api_version="2024-12-01-preview",
            )
        )
        self.last_messages: list[dict[str, str]] = []

    async def chat_completion(self, messages, **kwargs) -> str:  # type: ignore[override]
        self.last_messages = messages
        return (
            '{"answer": "AcadLift was founded by **Ankur Manna** and **Alok Guha**.", '
            '"followups": ["What is AcadLift\'s 5-stage loop?", "How does the Student workspace work?"]}'
        )


def test_chat_api_status_and_grounded_answer(monkeypatch) -> None:
    retriever = WebsiteRAGRetriever.load_or_build()
    stub_client = _StubAzureClient()
    service = WebsiteChatbotService(retriever=retriever, client=stub_client)

    chat_route._REQUEST_LOG.clear()
    monkeypatch.setattr(chat_route, "get_chatbot_service", lambda: service)

    client = TestClient(app)

    status_res = client.get("/api/v1/chat/status")
    assert status_res.status_code == 200
    status_body = status_res.json()
    assert status_body["configured"] is True
    assert status_body["chunks_indexed"] >= 15
    assert status_body["deployment"] == "gpt-5-mini"

    ask_res = client.post(
        "/api/v1/chat",
        json={
            "message": "Who built AcadLift?",
            "history": [{"role": "user", "content": "Tell me about AcadLift"}],
            "max_sources": 3,
        },
    )
    assert ask_res.status_code == 200
    body = ask_res.json()
    assert "Ankur Manna" in body["answer"]
    assert len(body["sources"]) >= 1
    assert len(body["sources"]) <= 3
    assert len(body["suggested_followups"]) == 2
    assert body["model"] == "gpt-5-mini"

    # Verify retrieved website context was injected into the system prompt
    assert stub_client.last_messages
    assert stub_client.last_messages[0]["role"] == "system"
    assert "ACADLIFT WEBSITE CONTEXT" in stub_client.last_messages[0]["content"]
    assert "Ankur Manna" in stub_client.last_messages[0]["content"]


def test_chat_api_rejects_blank_message(monkeypatch) -> None:
    retriever = WebsiteRAGRetriever.load_or_build()
    service = WebsiteChatbotService(retriever=retriever, client=_StubAzureClient())
    chat_route._REQUEST_LOG.clear()
    monkeypatch.setattr(chat_route, "get_chatbot_service", lambda: service)

    client = TestClient(app)
    res = client.post("/api/v1/chat", json={"message": "   "})
    assert res.status_code == 422


def test_chatbot_service_direct_followup_context() -> None:
    from app.rag.chatbot import _build_retrieval_query

    q = _build_retrieval_query(
        "What about pricing?",
        [ChatMessage(role="user", content="How does AcadLift sell to Indian schools?")],
    )
    assert "Indian schools" in q and "pricing" in q
