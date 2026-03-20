from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .graph import neo4j_client
from .memory_extractor import extract_memory
from .models import ChatMessage, ExtractionResult, RevisionAnswer, RevisionQuery
from .retrieval import build_revision_answer


app = FastAPI(
    title="Interview Prep Memory",
    version="0.1.0",
    description=(
        "Graph-based interview preparation memory system. "
        "All memory is user-isolated and stored in Neo4j."
    ),
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest_chat", response_model=dict)
async def ingest_chat(message: ChatMessage) -> dict:
    """Ingest a raw chat message and write extracted memory into Neo4j.

    - Uses LLM-based structured extraction (no manual rules).
    - If the message is not an interview event, no memory is written.
    - If the LLM call fails (e.g. rate limit), we return a graceful
      error payload instead of a 500 to keep the UI responsive.
    """
    try:
        extraction: ExtractionResult | None = await extract_memory(message)
    except Exception as exc:
        # Surface LLM/config issues clearly to the caller.
        return {
            "stored": False,
            "reason": "llm_error",
            "detail": str(exc),
        }
    if extraction is None:
        return {"stored": False, "reason": "no_interview_event_detected"}

    payload = extraction.dict()
    neo4j_client.upsert_interview_memory(payload)
    return {"stored": True, "extraction": payload}


@app.post("/revision_advice", response_model=RevisionAnswer)
async def revision_advice(query: RevisionQuery) -> RevisionAnswer:
    """Return personalized revision advice for a user.

    - Retrieval is graph-first.
    - Retrieval time (excluding LLM) is measured and returned in ms.
    - Answer is grounded in retrieved memory and includes citations.
    - If memory is missing/insufficient, the answer MUST say:
      \"I don't know yet.\"
    """
    try:
        result = await build_revision_answer(
            user_id=query.user_id,
            question=query.question,
            max_items=query.max_items,
        )
    except Exception as exc:  # pragma: no cover - simple error guard
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return result


@app.get("/user_graph/{user_id}", response_model=dict)
async def user_graph(user_id: str) -> dict:
    """Return a simplified node/edge graph for the given user.

    Used by the Streamlit Graph View tab to render a mind-map.
    """
    graph_data = neo4j_client.get_user_mindmap(user_id=user_id)
    return graph_data


