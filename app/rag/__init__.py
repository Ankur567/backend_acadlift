"""Website-wide RAG (Retrieval-Augmented Generation) package for the AcadLift product chatbot."""

from app.rag.chatbot import (
    ChatMessage,
    ChatReply,
    ChatSource,
    WebsiteChatbotService,
    get_chatbot_service,
)
from app.rag.retriever import RetrievalResult, WebsiteRAGRetriever

__all__ = [
    "ChatMessage",
    "ChatReply",
    "ChatSource",
    "RetrievalResult",
    "WebsiteChatbotService",
    "WebsiteRAGRetriever",
    "get_chatbot_service",
]
