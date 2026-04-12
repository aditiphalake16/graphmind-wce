## Interview Prep Memory

Backend + UI for a graph-based interview preparation memory assistant.

### Overview

This project implements an **automatic, graph-based memory system** for interview preparation. It:

- Stores user-specific interview attempts and weak points in Neo4j.
- Extracts memory automatically from free-form chat using an LLM-based structured extractor.
- Retrieves weak points via graph traversal (RAG-style) to generate revision advice.
- Enforces **per-user isolation** in the graph layer.

### Tech Stack

- **Backend**: FastAPI
- **Graph DB**: Neo4j
- **LLM**: Any OpenAI-compatible free-tier endpoint (Groq, NVIDIA, etc.), configured via environment variables.
- **UI**: Streamlit

### High-Level Flow

1. User chats with the assistant about interviews.
2. Backend calls an LLM **extractor** to turn chat text into structured JSON (company, topics, weak points, confidence, etc.).
3. Extracted memory is written into Neo4j as a small subgraph under that user.
4. For queries like “What should I revise before my next interview?”:
   - Backend traverses the Neo4j graph for that user’s weak points.
   - Ranks them by recency and confidence.
   - Assembles a context pack and measures **retrieval latency (ms)**.
   - Calls an LLM **answerer** to generate grounded advice + drills, with citations to underlying memory nodes.

### Running the Project (High Level)

1. Configure environment variables in a root `.env` file or your shell.
2. Start Neo4j and create a database for this app.
3. Install dependencies from `requirements.txt`.
4. Start the backend and frontend servers.

## How to Run

### Option A — Windows one-click

Double-click `run.bat` from the project root.

### Option B — Manual (two terminals)

Terminal 1 (Backend):

```powershell
cd D:\Neo4try
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2 (Frontend):

```powershell
cd D:\Neo4try
streamlit run frontend\streamlit_app.py
```

### Verify the services

- Backend health: `http://127.0.0.1:8000/health`
- API docs: `http://127.0.0.1:8000/docs`

### Notes

- The backend code lives in `backend/app/main.py`.
- The Streamlit UI is `frontend/streamlit_app.py`.
- If the frontend cannot reach the backend, the UI now displays a clear startup error.

