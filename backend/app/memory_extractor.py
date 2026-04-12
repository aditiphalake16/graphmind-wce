from __future__ import annotations

import json
from typing import Any, Dict

import httpx

from .config import settings
from .models import ChatMessage, ExtractionResult, WeakPointPayload


EXTRACTION_SYSTEM_PROMPT = """
You are an AI assistant that extracts structured interview-preparation memory
from raw chat messages. The user is reflecting on interviews, questions, weak
points, or learning activity.

Your job is to detect useful learning events even if the word "interview" is
not explicitly present.

Event type classification
-------------------------
Classify each message into ONE of these event types:
- "real_interview"
- "mock_interview"
- "preparation"
- "reflection"
- "learning"

Use these hints (not strict rules):
- real_interview_keywords: "interview", "technical round", "hr round", "interviewer"
- mock_interview_keywords: "mock interview", "practice interview", "practice session"
- learning_keywords: "learned", "studied", "revised", "practiced"

Even if none of these words appear, pick the closest event_type based on intent.

Structured output
-----------------
Return ONLY valid JSON with this exact structure:
{
  "event_type": "real_interview" | "mock_interview" | "preparation" | "reflection" | "learning",
  "company": string | null,
  "topics": string[],            // high-level topics (e.g. "SQL Joins", "Kirchhoff laws")
  "strengths": string[],         // topics where the user seems strong or confident
  "weaknesses": string[],        // topics where the user struggled, was confused, or made mistakes
  "weak_points": [
    {
      "description": string,     // human-readable weakness description
      "confidence_score": float, // 0.0 - 1.0 (your confidence this is a true weakness)
      "topics": string[] | null  // optional topic tags for this weakness
    }
  ],
  "question_text": string | null,
  "interview_timestamp": string | null, // ISO-8601 if present, else null
  "overall_confidence": float          // 0.0 - 1.0, overall extraction confidence
}

Guidelines:
- ALWAYS choose an event_type; do NOT omit it.
- Company extraction:
  - If the message names a specific employer/company (e.g. "I attended a Google interview", "interview at Amazon", "Microsoft HR round"),
    set "company" to ONLY the company name (e.g. "Google", "Amazon", "Microsoft").
  - Do not include phrases like "at", "interview", "company".
  - If no company is explicitly mentioned, set "company" to null.
- If the message contains any useful interview / learning information
  (topics, strengths, weaknesses), populate the corresponding fields.
- Only leave topics/strengths/weaknesses empty when there is genuinely no
  interview- or learning-related information.

Do not include any additional fields or text.
"""


async def call_llm_for_extraction(message: ChatMessage) -> Dict[str, Any]:
    """Call an OpenAI-compatible chat completion endpoint to get structured JSON.

    This is intentionally minimal and provider-agnostic. Point `LLM_API_BASE`
    to any compatible free-tier endpoint (e.g. Groq, NVIDIA, etc.).
    """
    payload = {
        "model": settings.llm_model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": message.text,
            },
        ],
        "temperature": 0.1,
    }

    async with httpx.AsyncClient(base_url=settings.llm_api_base, timeout=30.0) as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    content = data["choices"][0]["message"]["content"]
    # `response_format: json_object` should guarantee this is JSON,
    # but we still parse to be safe.
    return json.loads(content)


async def extract_memory(message: ChatMessage) -> ExtractionResult | None:
    """Run LLM-based extraction and normalize into `ExtractionResult`.

    Returns None if the message is not an interview event / has no useful memory.
    """
    raw = await call_llm_for_extraction(message)

    topics = raw.get("topics") or []

    # Prefer explicit weaknesses list if provided; fall back to weak_points.
    weaknesses_topics = raw.get("weaknesses") or []
    weak_points_raw = raw.get("weak_points") or []
    weak_points: list[WeakPointPayload] = []

    # Normalize company name extracted by the LLM.
    company = raw.get("company")
    if isinstance(company, str):
        company = company.strip()
        # Basic cleanup of common "unknown" placeholders.
        lowered = company.lower()
        if lowered in {"", "unknown", "null", "none", "n/a"}:
            company = None

    for wp in weak_points_raw:
        try:
            weak_points.append(
                WeakPointPayload(
                    description=wp.get("description", "").strip(),
                    confidence_score=float(wp.get("confidence_score", 0.5)),
                    topics=wp.get("topics") or None,
                )
            )
        except Exception:
            # Skip malformed weak point entries rather than failing the whole extraction
            continue

    return ExtractionResult(
        user_id=message.user_id,
        original_text=message.text,
        company=company,
        topics=topics,
        strengths=raw.get("strengths") or [],
        weak_points=weak_points,
        question_text=raw.get("question_text"),
        interview_timestamp=raw.get("interview_timestamp") or message.timestamp,
        source="chat",
        confidence_score=float(raw.get("overall_confidence", 0.5)),
    )


