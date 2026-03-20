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

1. Configure environment variables (see `backend/app/config.py` once created).
2. Start Neo4j and create a database for this app.
3. Install backend dependencies and run FastAPI with Uvicorn.
4. Run the Streamlit UI to talk to the assistant.

Implementation is built incrementally; not all features may be completed yet. Check `backend/app` files for current capabilities.

