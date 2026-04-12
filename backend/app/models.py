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
    strengths: List[str] = []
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
    llm_time_ms: float
    citations: List[MemoryCitation]


class RoadmapRequest(BaseModel):
    user_id: str
    company_name: str
    role: str
    days_left: int = Field(..., ge=1, le=90)


class RoadmapResponse(BaseModel):
    company_name: str
    role: str
    days_left: int
    roadmap: str
    weak_points_used: List[str]
    llm_latency_ms: float
    retrieval_latency_ms: float


class ConversationMessage(BaseModel):
    role: str
    content: str


class ResumeProject(BaseModel):
    name: str
    description: str
    technologies: List[str] = []
    impact: Optional[str] = None


class ResumeExperience(BaseModel):
    company: str
    role: str
    duration: str
    description: str
    achievements: List[str] = []


class ResumeEducation(BaseModel):
    degree: str
    institution: str
    year: str


class ResumeData(BaseModel):
    candidate_name: str
    skills: List[str] = []
    projects: List[ResumeProject] = []
    experience: List[ResumeExperience] = []
    education: List[ResumeEducation] = []
    total_experience_years: float
    resume_summary: str
    target_role: Optional[str] = None
    target_company: Optional[str] = None


class ResumeUploadResponse(BaseModel):
    session_id: str
    user_id: str
    candidate_name: str
    skills: List[str]
    projects: List[ResumeProject]
    experience: List[ResumeExperience]
    education: List[ResumeEducation]
    total_experience_years: float
    resume_summary: str
    llm_latency_ms: float
    storage_saved: bool = True
    storage_error: Optional[str] = None


class InterviewQuestionRequest(BaseModel):
    session_id: str
    user_id: str
    conversation_history: List[ConversationMessage]
    question_number: int = Field(..., ge=1)


class InterviewQuestionResponse(BaseModel):
    question: str
    question_type: str
    question_number: int
    is_final_question: bool


class EvaluateAnswerRequest(BaseModel):
    session_id: str
    user_id: str
    question: str
    answer: str
    question_type: str
    conversation_history: List[ConversationMessage]


class EvaluateAnswerResponse(BaseModel):
    feedback: str
    score: float
    strong_points: List[str]
    weak_points: List[str]
    llm_latency_ms: float


class FinalInterviewFeedbackRequest(BaseModel):
    session_id: str
    user_id: str
    conversation_history: List[ConversationMessage]
    all_scores: List[float]


class FinalInterviewFeedbackResponse(BaseModel):
    overall_score: float
    overall_feedback: str
    top_strengths: List[str]
    top_weak_areas: List[str]
    recommended_topics: List[str]
    interview_summary: str
    llm_latency_ms: float


class SaveInterviewToMemoryRequest(BaseModel):
    session_id: str
    user_id: str
    company_name: str
    role: str
    overall_score: float
    strengths: List[str]
    weak_points: List[str]
    recommended_topics: List[str]
    interview_summary: str


class SaveInterviewToMemoryResponse(BaseModel):
    status: str
    nodes_created: int


