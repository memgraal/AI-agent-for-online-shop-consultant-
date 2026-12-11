"""Backward-compatible schema exports; prefer importing feature modules directly."""

from app.schemas.conversation.chat import ChatMessage, ChatRequest, ChatResponse, WebSocketChatRequest
from app.schemas.content.faq import FAQAnalysisRequest, FAQAnalysisResponse, FAQCluster, FAQQuestionInput
from app.schemas.content.knowledge import KnowledgeDocumentInput

__all__ = [
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "FAQAnalysisRequest",
    "FAQAnalysisResponse",
    "FAQCluster",
    "FAQQuestionInput",
    "KnowledgeDocumentInput",
    "WebSocketChatRequest",
]
