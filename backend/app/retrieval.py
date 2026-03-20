from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple

import httpx

from .config import settings
from .graph import neo4j_client
from .models import MemoryCitation, RevisionAnswer


ANSWER_SYSTEM_PROMPT = """
You are an interview preparation coach.
You are given ONLY structured memory about a single user's past interviews
and weaknesses. You must:

- Suggest what they should revise before their next interview.
- Focus on the topics and weak points provided.
- Propose 3-5 concrete follow-up drill questions per major weak topic.

STRICT RULES:
- Base your answer ONLY on the provided memory JSON.
- If the memory is empty or clearly insufficient, say exactly:
  "I don't know yet." and briefly explain that you need more interview history.
- Do NOT invent companies, topics, or questions that are not in the memory.
"""


def format_memory_for_llm(weak_points: List[Dict[str, Any]]) -> str:
    """Serialize memory slices as a compact JSON string for the LLM."""
    return json.dumps(weak_points, ensure_ascii=False, indent=2)


async def call_llm_for_revision_advice(
    user_question: str, weak_points: List[Dict[str, Any]]
) -> str:
    """Call the LLM to generate revision advice, grounded in memory."""
    if not weak_points:
        # Enforce required behavior without even calling the LLM.
        return "I don't know yet. I need more interview history before I can suggest targeted revisions."

    memory_json = format_memory_for_llm(weak_points)
    payload = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "User question:\n"
                    f"{user_question}\n\n"
                    "Memory JSON (for this user only):\n"
                    f"{memory_json}"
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


def retrieve_memory_for_revision(user_id: str, limit: int = 10) -> Tuple[List[Dict[str, Any]], float]:
    """Graph-first retrieval + timing (ms), without any LLM calls."""
    start = time.perf_counter()
    weak_points = neo4j_client.get_weak_points_for_revision(user_id=user_id, limit=limit)
    end = time.perf_counter()
    elapsed_ms = (end - start) * 1000.0
    return weak_points, elapsed_ms


async def build_revision_answer(
    user_id: str, question: str, max_items: int = 10
) -> RevisionAnswer:
    """Full retrieval + answer pipeline.

    - Graph traversal is timed separately.
    - Answer is grounded in retrieved memory.
    - Returns citations for transparency.
    """
    weak_points, retrieval_time_ms = retrieve_memory_for_revision(
        user_id=user_id, limit=max_items
    )

    answer_text = await call_llm_for_revision_advice(question, weak_points)

    citations: List[MemoryCitation] = []
    for record in weak_points:
        citations.append(
            MemoryCitation(
                weak_id=record["weak_id"],
                attempt_id=record["attempt_id"],
                question_id=record["question_id"],
                interview_id=record["interview_id"],
                company_id=record.get("company_id"),
            )
        )

    return RevisionAnswer(
        answer=answer_text,
        retrieval_time_ms=retrieval_time_ms,
        citations=citations,
    )


