import json
from typing import Any, Dict, List

import requests
import streamlit as st


BACKEND_URL = "http://localhost:8000"


def ingest_chat(user_id: str, text: str) -> Dict[str, Any]:
    resp = requests.post(
        f"{BACKEND_URL}/ingest_chat",
        json={"user_id": user_id, "text": text},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def get_revision_advice(user_id: str) -> Dict[str, Any]:
    resp = requests.post(
        f"{BACKEND_URL}/revision_advice",
        json={"user_id": user_id, "question": "What should I revise before my next interview?"},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def get_user_graph(user_id: str) -> Dict[str, Any]:
    resp = requests.get(
        f"{BACKEND_URL}/user_graph/{user_id}",
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def build_graphviz_from_mindmap(data: Dict[str, Any]) -> str:
    """Convert backend node/edge data into a Graphviz DOT string."""
    nodes: List[Dict[str, Any]] = data.get("nodes", [])
    edges: List[Dict[str, Any]] = data.get("edges", [])

    def label_for_node(node: Dict[str, Any]) -> str:
        ntype = node.get("type", "")
        props = node.get("properties", {}) or {}
        if ntype == "User":
            return f"User: {props.get('user_id', '')}"
        if ntype == "Interview":
            return f"Interview @ {props.get('company', '')}"
        if ntype == "Company":
            return f"Company: {props.get('name', '')}"
        if ntype == "Question":
            text = props.get("text", "")
            return f"Q: {text[:40]}{'…' if len(text) > 40 else ''}"
        if ntype == "AnswerAttempt":
            desc = props.get("description", "")
            return f"Attempt: {desc[:40]}{'…' if len(desc) > 40 else ''}"
        if ntype == "WeakPoint":
            desc = props.get("description", "")
            return f"Weak: {desc[:40]}{'…' if len(desc) > 40 else ''}"
        if ntype == "Topic":
            return f"Topic: {props.get('name', '')}"
        return ntype

    lines: List[str] = []
    lines.append("digraph G {")
    lines.append('  rankdir=LR;')
    lines.append('  node [shape=box, style="rounded,filled", fillcolor="#f5f5f5", fontname="Arial"];')

    for node in nodes:
        nid = node["id"]
        label = label_for_node(node).replace('"', '\\"')
        lines.append(f'  "{nid}" [label="{label}"];')

    for edge in edges:
        src = edge["source"]
        tgt = edge["target"]
        etype = edge.get("type", "")
        lines.append(f'  "{src}" -> "{tgt}" [label="{etype}"];')

    lines.append("}")
    return "\n".join(lines)


st.set_page_config(page_title="Interview Prep Memory", layout="wide")
st.title("Interview Prep Memory")

with st.sidebar:
    st.header("User")
    user_id = st.text_input("User ID", value="demo-user")
    if not user_id:
        st.warning("Please enter a user ID. All memory is scoped per-user.")

tab_chat, tab_revision, tab_graph = st.tabs(["Chat", "Revision Advice", "Graph View"])

with tab_chat:
    st.subheader("Chat about your interviews")
    chat_text = st.text_area(
        "Describe your recent interview experience:",
        height=150,
        placeholder="Example: I struggled with SQL joins in my Amazon interview...",
    )
    if st.button("Send & Learn", type="primary", disabled=not bool(user_id and chat_text.strip())):
        try:
            result = ingest_chat(user_id=user_id, text=chat_text.strip())
            st.success("Message processed.")
            st.json(result)
        except Exception as e:  # pragma: no cover - UI guard
            st.error(f"Error: {e}")

with tab_revision:
    st.subheader("What should I revise?")
    if st.button("Get personalized revision advice", disabled=not bool(user_id)):
        try:
            result = get_revision_advice(user_id=user_id)
            st.markdown(f"**Retrieval time:** {result['retrieval_time_ms']:.2f} ms")
            st.markdown("### Answer")
            st.write(result["answer"])

            st.markdown("### Citations (graph nodes)")
            st.json(result["citations"])
        except Exception as e:  # pragma: no cover - UI guard
            st.error(f"Error: {e}")

with tab_graph:
    st.subheader("Graph View (mind-map)")
    if not user_id:
        st.info("Enter a user ID in the sidebar to view their graph.")
    else:
        if st.button("Refresh graph"):
            try:
                data = get_user_graph(user_id=user_id)
                if not data.get("nodes"):
                    st.info("No graph data yet for this user. Chat about an interview first.")
                else:
                    dot = build_graphviz_from_mindmap(data)
                    st.graphviz_chart(dot)
            except Exception as e:  # pragma: no cover - UI guard
                st.error(f"Error loading graph: {e}")

