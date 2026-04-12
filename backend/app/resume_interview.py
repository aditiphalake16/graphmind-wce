from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from .config import settings
from .graph import neo4j_client
from .interview_engine import (
    evaluate_single_answer,
    generate_final_feedback,
    generate_interview_question,
    parse_resume_with_llm,
)
from .models import (
    ConversationMessage,
    EvaluateAnswerRequest,
    EvaluateAnswerResponse,
    FinalInterviewFeedbackRequest,
    FinalInterviewFeedbackResponse,
    InterviewQuestionRequest,
    InterviewQuestionResponse,
    ResumeData,
    ResumeUploadResponse,
    SaveInterviewToMemoryRequest,
    SaveInterviewToMemoryResponse,
)
from .resume_parser import extract_text_from_file


router = APIRouter(tags=["resume_interview"])


@router.post("/upload_resume", response_model=ResumeUploadResponse)
async def upload_resume(
    user_id: str = Form(...),
    target_role: str = Form(...),
    target_company: Optional[str] = Form(None),
    file: UploadFile = File(...),
) -> ResumeUploadResponse:
    if not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required")
    if not target_role.strip():
        raise HTTPException(status_code=400, detail="target_role is required")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded resume is empty")

    try:
        raw_text = extract_text_from_file(file_bytes, file.filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="Unable to extract text from the uploaded resume")

    session_id = str(uuid.uuid4())
    parsed_resume = await parse_resume_with_llm(
        raw_text=raw_text,
        target_role=target_role,
        target_company=target_company or "Unknown",
    )

    resume_data = ResumeData(
        candidate_name=parsed_resume.get("candidate_name", "Unknown"),
        skills=parsed_resume.get("skills", []),
        projects=parsed_resume.get("projects", []),
        experience=parsed_resume.get("experience", []),
        education=parsed_resume.get("education", []),
        total_experience_years=parsed_resume.get("total_experience_years", 0.0),
        resume_summary=parsed_resume.get("resume_summary", ""),
        target_role=target_role,
        target_company=target_company,
    )

    storage_saved = True
    storage_error = None
    try:
        neo4j_client.store_resume(
            user_id=user_id,
            session_id=session_id,
            resume_data=resume_data.dict(),
        )
    except Exception as exc:
        storage_saved = False
        storage_error = str(exc)
        print(f"[UPLOAD RESUME] Warning: failed to store resume for user {user_id}, session {session_id}: {exc}")

    return ResumeUploadResponse(
        session_id=session_id,
        user_id=user_id,
        candidate_name=resume_data.candidate_name,
        skills=resume_data.skills,
        projects=resume_data.projects,
        experience=resume_data.experience,
        education=resume_data.education,
        total_experience_years=resume_data.total_experience_years,
        resume_summary=resume_data.resume_summary,
        llm_latency_ms=parsed_resume.get("llm_latency_ms", 0.0),
        storage_saved=storage_saved,
        storage_error=storage_error,
    )


@router.post("/interview_question", response_model=InterviewQuestionResponse)
async def interview_question(request: InterviewQuestionRequest) -> InterviewQuestionResponse:
    resume_data = neo4j_client.get_resume_data(session_id=request.session_id)
    if resume_data is None:
        raise HTTPException(status_code=404, detail="Resume session not found")

    question = await generate_interview_question(
        resume_data=resume_data,
        conversation_history=request.conversation_history,
        question_number=request.question_number,
    )
    return InterviewQuestionResponse(**question)


@router.post("/evaluate_answer", response_model=EvaluateAnswerResponse)
async def evaluate_answer(request: EvaluateAnswerRequest) -> EvaluateAnswerResponse:
    resume_data = neo4j_client.get_resume_data(session_id=request.session_id)
    if resume_data is None:
        raise HTTPException(status_code=404, detail="Resume session not found")

    evaluation = await evaluate_single_answer(
        question=request.question,
        answer=request.answer,
        question_type=request.question_type,
        resume_data=resume_data,
    )
    return EvaluateAnswerResponse(**evaluation)


@router.post(
    "/final_interview_feedback",
    response_model=FinalInterviewFeedbackResponse,
)
async def final_interview_feedback(
    request: FinalInterviewFeedbackRequest,
) -> FinalInterviewFeedbackResponse:
    resume_data = neo4j_client.get_resume_data(session_id=request.session_id)
    if resume_data is None:
        raise HTTPException(status_code=404, detail="Resume session not found")

    feedback = await generate_final_feedback(
        conversation_history=request.conversation_history,
        all_scores=request.all_scores,
        resume_data=resume_data,
    )
    return FinalInterviewFeedbackResponse(**feedback)


@router.post("/save_interview_to_memory", response_model=SaveInterviewToMemoryResponse)
async def save_interview_to_memory(
    request: SaveInterviewToMemoryRequest,
) -> SaveInterviewToMemoryResponse:
    if not request.company_name.strip() or not request.role.strip():
        raise HTTPException(status_code=400, detail="company_name and role are required")

    nodes_created = neo4j_client.store_interview_session(
        user_id=request.user_id,
        session_id=request.session_id,
        company_name=request.company_name,
        role=request.role,
        score=request.overall_score,
        strengths=request.strengths,
        weak_points=request.weak_points,
        topics=request.recommended_topics,
        interview_summary=request.interview_summary,
    )
    return SaveInterviewToMemoryResponse(status="saved", nodes_created=nodes_created)
