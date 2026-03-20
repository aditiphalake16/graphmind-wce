from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Raw chat input from the user."""

    user_id: str = Field(..., description="Logical user identifier")
    text: str = Field(..., description="Full text of the chat message")
    timestamp: Optional[str] = Field(
        None, description="ISO-8601 timestamp when the message was sent"
    )


class WeakPointPayload(BaseModel):
    description: str
    confidence_score: float
    topics: Optional[List[str]] = None


class ExtractionResult(BaseModel):
    """Structured memory extracted from a single chat message."""

    user_id: str
    # Original raw message text, used for (:Message) nodes
    original_text: str
    company: Optional[str]
    topics: List[str]
    weak_points: List[WeakPointPayload]
    question_text: Optional[str]
    interview_timestamp: Optional[str]
    source: str = "chat"
    confidence_score: float = 0.5


class RevisionQuery(BaseModel):
    user_id: str
    question: str = "What should I revise before my next interview?"
    max_items: int = 10


class MemoryCitation(BaseModel):
    """Reference to specific graph nodes used to ground an answer."""

    weak_id: int
    attempt_id: int
    question_id: int
    interview_id: int
    company_id: Optional[int]


class RevisionAnswer(BaseModel):
    answer: str
    retrieval_time_ms: float
    citations: List[MemoryCitation]


