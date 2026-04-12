from __future__ import annotations

import time
from typing import List

import httpx
from fastapi import APIRouter, HTTPException

from .config import settings
from .graph import neo4j_client
from .models import RoadmapRequest, RoadmapResponse

router = APIRouter(tags=["roadmap"])

ROADMAP_SYSTEM_PROMPT = """
You are an expert technical interview coach. Your job is to create a detailed,
day-by-day interview preparation roadmap tailored to the company, role, and
the candidate's known weak areas. Be specific, actionable, and realistic.
"""


def build_roadmap_prompt(
    company_name: str,
    role: str,
    days_left: int,
    weak_points: List[str],
) -> str:
    if weak_points:
        weak_points_list = "\n".join(f"- {wp}" for wp in weak_points)
    else:
        weak_points_list = "None. The candidate has no recorded weak points yet."

    return (
        f"Generate a {days_left}-day interview preparation roadmap for a candidate "
        f"applying for the role of {role} at {company_name}.\n\n"
        "The candidate has the following known weak points based on their past interviews:\n"
        f"{weak_points_list}\n\n"
        "The roadmap should:\n"
        "1. Be divided into phases (e.g., Foundations, Core DSA, System Design, Company-Specific Prep, "
        "   Mock Interviews)\n"
        "2. Assign specific topics to each day or group of days\n"
        "3. Prioritize fixing weak points early in the plan\n"
        "4. Include company-specific focus areas (e.g., for Google: heavy DSA + system design; "
        "   for Amazon: leadership principles + DSA; for startups: full-stack + problem solving)\n"
        "5. Include resource suggestions (LeetCode patterns, books, YouTube channels) where relevant\n"
        "6. End with a final 2–3 day revision and mock interview phase\n"
        "7. Format the output in clean Markdown with headers, bullet points, and day labels\n"
        "8. If days_left is less than 7, compress the plan into daily tasks with clear priorities."
    )


async def call_llm_for_roadmap(
    company_name: str,
    role: str,
    days_left: int,
    weak_points: List[str],
) -> str:
    payload = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": ROADMAP_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_roadmap_prompt(
                    company_name=company_name,
                    role=role,
                    days_left=days_left,
                    weak_points=weak_points,
                ),
            },
        ],
        "temperature": 0.3,
    }

    async with httpx.AsyncClient(base_url=settings.llm_api_base, timeout=60.0) as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    return data["choices"][0]["message"]["content"]


def build_fallback_roadmap(
    company_name: str,
    role: str,
    days_left: int,
    weak_points: List[str],
) -> str:
    weak_section = (
        "\n".join(f"- {wp}" for wp in weak_points)
        if weak_points
        else "No recorded weak points. Focus on fundamentals and practice."
    )
    return (
        f"**{days_left}-Day Interview Preparation Roadmap for {company_name} {role}**\n\n"
        "### Overview\n"
        "Build a stable foundation, practice core problems, prepare company-specific topics, and finish with mock interviews.\n\n"
        "### Weak points to address\n"
        f"{weak_section}\n\n"
        "### Plan\n"
        "1. Foundation and core concepts\n"
        "2. Data structures and algorithms\n"
        "3. System design and architecture\n"
        "4. Company-specific preparation\n"
        "5. Mock interviews and review\n"
    )


@router.post("/generate_roadmap", response_model=RoadmapResponse)
async def generate_roadmap(request: RoadmapRequest) -> RoadmapResponse:
    retrieval_start = time.perf_counter()
    try:
        weak_points = neo4j_client.get_user_weak_points(user_id=request.user_id)
    except Exception as exc:
        print(f"[ROADMAP] Warning: failed to retrieve weak points for user {request.user_id}: {exc}")
        weak_points = []
    retrieval_latency_ms = (time.perf_counter() - retrieval_start) * 1000.0

    llm_start = time.perf_counter()
    try:
        roadmap_text = await call_llm_for_roadmap(
            company_name=request.company_name,
            role=request.role,
            days_left=request.days_left,
            weak_points=weak_points,
        )
    except Exception as exc:
        print(f"[ROADMAP] LLM call failed: {exc}")
        roadmap_text = build_fallback_roadmap(
            company_name=request.company_name,
            role=request.role,
            days_left=request.days_left,
            weak_points=weak_points,
        )
    llm_latency_ms = (time.perf_counter() - llm_start) * 1000.0

    try:
        neo4j_client.store_roadmap(
            user_id=request.user_id,
            company_name=request.company_name,
            role=request.role,
            days_left=request.days_left,
            roadmap_text=roadmap_text,
        )
    except Exception as exc:
        print(f"[ROADMAP] Warning: failed to save roadmap for user {request.user_id}: {exc}")

    return RoadmapResponse(
        company_name=request.company_name,
        role=request.role,
        days_left=request.days_left,
        roadmap=roadmap_text,
        weak_points_used=weak_points,
        llm_latency_ms=llm_latency_ms,
        retrieval_latency_ms=retrieval_latency_ms,
    )
