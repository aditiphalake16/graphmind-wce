from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .config import settings
from .graph import neo4j_client
from .memory_extractor import extract_memory
from .models import ChatMessage, ExtractionResult, RevisionAnswer, RevisionQuery
from .retrieval import build_revision_answer
from .resume_interview import router as resume_interview_router
from .roadmap import router as roadmap_router


app = FastAPI(
    title="Interview Prep Memory",
    version="0.1.0",
    description=(
        "Graph-based interview preparation memory system. "
        "All memory is user-isolated and stored in Neo4j."
    ),
)

app.include_router(resume_interview_router)
app.include_router(roadmap_router)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.on_event("startup")
async def startup_checks() -> None:
    required = [
        "neo4j_uri",
        "neo4j_user",
        "neo4j_password",
        "llm_api_base",
        "llm_api_key",
        "llm_model",
    ]
    missing = [key for key in required if not getattr(settings, key, None)]
    if missing:
        print(f"[STARTUP ERROR] Missing environment values: {missing}")
    else:
        print("[STARTUP OK] All required environment values found.")
        try:
            with neo4j_client.session() as session:
                session.run("RETURN 1")
            print("[STARTUP OK] Neo4j connectivity validated.")
        except Exception as exc:
            print(f"[STARTUP ERROR] Neo4j connection failed: {exc}")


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
    try:
        neo4j_client.upsert_interview_memory(payload)
    except Exception as exc:
        # Aura connectivity/routing can be transient; keep the UI alive.
        return {
            "stored": False,
            "reason": "neo4j_error",
            "detail": str(exc),
        }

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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)


