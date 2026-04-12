import json
import time
from typing import Any, Dict, List, Optional

import httpx

from .config import settings


def _clean_json_text(json_text: str) -> str:
    text = json_text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.strip("`")
    return text.strip()


def _extract_json_payload(text: str) -> Dict[str, Any]:
    text = text.strip()
    if not text:
        raise ValueError("Empty LLM response")

    # Attempt direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find the first balanced JSON object in the text.
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response")

    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : index + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    break

    raise ValueError("Unable to parse JSON from LLM response")


async def _call_llm(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": 0.3,
    }
    async with httpx.AsyncClient(base_url=settings.llm_api_base, timeout=90.0) as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()


async def parse_resume_with_llm(
    raw_text: str,
    target_role: str,
    target_company: str,
) -> Dict[str, Any]:
    system_prompt = (
        "You are an expert resume parser. Extract structured information from the resume text. "
        "Return ONLY valid JSON with no markdown formatting."
    )
    user_prompt = (
        "Parse this resume and return a JSON object with these exact keys:\n"
        "- candidate_name: string\n"
        "- skills: array of strings (all technical and soft skills)\n"
        "- projects: array of objects with keys: name, description, technologies (array), impact\n"
        "- experience: array of objects with keys: company, role, duration, description, achievements\n"
        "- education: array of objects with keys: degree, institution, year\n"
        "- total_experience_years: number\n"
        "- resume_summary: 2-3 sentence professional summary\n\n"
        f"Resume text:\n{raw_text}\n\n"
        f"Target role: {target_role}\n"
        f"Target company: {target_company}\n\n"
        "Return ONLY the JSON object, no explanation."
    )

    start = time.perf_counter()
    try:
        response = await _call_llm(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        content = response["choices"][0]["message"]["content"]
        payload = _extract_json_payload(_clean_json_text(content))
    except Exception:
        payload = {
            "candidate_name": "Unknown",
            "skills": [],
            "projects": [],
            "experience": [],
            "education": [],
            "total_experience_years": 0.0,
            "resume_summary": raw_text.strip().replace("\n", " ")[:300].strip(),
        }
    llm_latency_ms = (time.perf_counter() - start) * 1000.0
    payload["llm_latency_ms"] = llm_latency_ms
    payload.setdefault("skills", [])
    payload.setdefault("projects", [])
    payload.setdefault("experience", [])
    payload.setdefault("education", [])
    payload.setdefault("candidate_name", "Unknown")
    payload.setdefault("resume_summary", "")
    payload.setdefault("total_experience_years", 0.0)
    return payload


async def generate_interview_question(
    resume_data: Dict[str, Any],
    conversation_history: List[Dict[str, str]],
    question_number: int,
) -> Dict[str, Any]:
    system_prompt = (
        "You are a senior technical interviewer at a top tech company. You are conducting a "
        "personalized interview based on the candidate's actual resume. Ask ONE question at a time. "
        "Make questions specific to their actual projects, skills, and experience. Return ONLY valid JSON."
    )
    project_text = "\n".join(
        [
            f"- {p.get('name', 'Unnamed project')}: {p.get('description', '')} (tech: {', '.join(p.get('technologies', []))})"
            for p in resume_data.get("projects", [])
        ]
    )
    experience_text = "\n".join(
        [
            f"- {e.get('role', '')} at {e.get('company', '')} ({e.get('duration', '')}): {e.get('description', '')}"
            for e in resume_data.get("experience", [])
        ]
    )
    user_prompt = (
        f"You are interviewing a candidate for {resume_data.get('candidate_name', 'a candidate')} "
        f"for the role of {resume_data.get('target_role', 'the target role')} at {resume_data.get('target_company', 'the target company')}.\n\n"
        "Candidate profile:\n"
        f"- Skills: {', '.join(resume_data.get('skills', []))}\n"
        f"- Projects: {project_text if project_text else 'None'}\n"
        f"- Experience: {experience_text if experience_text else 'None'}\n"
        f"- Education: {resume_data.get('education', [])}\n\n"
        "Conversation so far:\n"
        + "\n".join([f"{item['role']}: {item['content']}" for item in conversation_history])
        + "\n\n"
        f"This is question number {question_number} of 8.\n\n"
        "Question strategy:\n"
        "- Questions 1-2: Ask about their most impressive project specifically (tech choices, challenges)\n"
        "- Questions 3-4: Ask technical depth questions based on their listed skills\n"
        "- Questions 5-6: Ask about a specific past work experience or achievement\n"
        "- Question 7: Ask a system design or architecture question relevant to their background\n"
        "- Question 8: Ask a behavioral question tied to something from their resume\n\n"
        "Return JSON: { question, question_type, is_final_question }"
    )
    start = time.perf_counter()
    try:
        response = await _call_llm(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        content = response["choices"][0]["message"]["content"]
        payload = _extract_json_payload(_clean_json_text(content))
    except Exception:
        payload = {
            "question": "Tell me about your most recent project and the technical challenges you solved.",
            "question_type": "project",
            "is_final_question": question_number >= 8,
        }
    payload["question_number"] = question_number
    payload.setdefault("question", "Tell me about your most recent project and the technical challenges you solved.")
    payload.setdefault("question_type", "project")
    payload.setdefault("is_final_question", question_number >= 8)
    payload["llm_latency_ms"] = (time.perf_counter() - start) * 1000.0
    return payload


async def evaluate_single_answer(
    question: str,
    answer: str,
    question_type: str,
    resume_data: Dict[str, Any],
) -> Dict[str, Any]:
    system_prompt = (
        "You are a strict but fair technical interviewer. Evaluate the candidate's answer concisely. "
        "Return ONLY valid JSON."
    )
    user_prompt = (
        f"Question asked: {question}\n"
        f"Question type: {question_type}\n"
        f"Candidate's answer: {answer}\n\n"
        "Evaluate this answer and return JSON:\n"
        "{\n"
        "  feedback: '2-3 sentences of specific feedback',\n"
        "  score: number between 0-10,\n"
        "  strong_points: array of strings,\n"
        "  weak_points: array of strings\n"
        "}"
    )
    start = time.perf_counter()
    try:
        response = await _call_llm(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        content = response["choices"][0]["message"]["content"]
        payload = _extract_json_payload(_clean_json_text(content))
    except Exception:
        payload = {
            "feedback": "Your answer showed some relevant points, but more detail and structure would make it stronger.",
            "score": 5.0,
            "strong_points": [],
            "weak_points": [],
        }
    payload.setdefault("feedback", "Your answer showed some relevant points, but more detail and structure would make it stronger.")
    payload.setdefault("score", 5.0)
    payload.setdefault("strong_points", [])
    payload.setdefault("weak_points", [])
    payload["llm_latency_ms"] = (time.perf_counter() - start) * 1000.0
    return payload


async def generate_final_feedback(
    conversation_history: List[Dict[str, str]],
    all_scores: List[float],
    resume_data: Dict[str, Any],
) -> Dict[str, Any]:
    system_prompt = (
        "You are a senior hiring manager giving post-interview feedback. "
        "Be honest, specific, and constructive. Return ONLY valid JSON."
    )
    average_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
    user_prompt = (
        "Here is the complete interview transcript:\n"
        + "\n".join([f"{item['role']}: {item['content']}" for item in conversation_history])
        + "\n\n"
        f"Individual answer scores: {all_scores}\n"
        f"Average score: {average_score}\n\n"
        f"Candidate's background: {resume_data.get('resume_summary', '')}\n\n"
        "Generate comprehensive feedback as JSON:\n"
        "{\n"
        "  overall_score: number,\n"
        "  overall_feedback: paragraph,\n"
        "  top_strengths: array of 3-5 strings,\n"
        "  top_weak_areas: array of 3-5 strings,\n"
        "  recommended_topics: array of specific topics to study,\n"
        "  interview_summary: 3-4 sentence overall summary\n"
        "}"
    )
    start = time.perf_counter()
    try:
        response = await _call_llm(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        content = response["choices"][0]["message"]["content"]
        payload = _extract_json_payload(_clean_json_text(content))
    except Exception:
        payload = {
            "overall_score": average_score,
            "overall_feedback": "The candidate showed potential but would benefit from clearer structure in answers and stronger technical depth in key areas.",
            "top_strengths": [],
            "top_weak_areas": [],
            "recommended_topics": [],
            "interview_summary": "The candidate has a solid foundation but should deepen technical preparation and refine communication around experience.",
        }
    payload.setdefault("overall_score", average_score)
    payload.setdefault("overall_feedback", "The candidate showed potential but would benefit from clearer structure in answers and stronger technical depth in key areas.")
    payload.setdefault("top_strengths", [])
    payload.setdefault("top_weak_areas", [])
    payload.setdefault("recommended_topics", [])
    payload.setdefault("interview_summary", "The candidate has a solid foundation but should deepen technical preparation and refine communication around experience.")
    payload["llm_latency_ms"] = (time.perf_counter() - start) * 1000.0
    return payload
