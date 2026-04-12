import json
from typing import Any, Dict, List, Optional

import requests
import streamlit as st


BACKEND_URL = "http://localhost:8000"


def check_backend_alive(base_url: str) -> bool:
    try:
        r = requests.get(f"{base_url}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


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
        json={
            "user_id": user_id,
            "question": "What should I revise before my next interview?",
            "max_items": 5,
        },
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


def generate_roadmap(user_id: str, company_name: str, role: str, days_left: int) -> Dict[str, Any]:
    resp = requests.post(
        f"{BACKEND_URL}/generate_roadmap",
        json={
            "user_id": user_id,
            "company_name": company_name,
            "role": role,
            "days_left": days_left,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


def upload_resume(
    user_id: str,
    target_role: str,
    target_company: str,
    resume_file: Any,
) -> Dict[str, Any]:
    files = {
        "file": (
            resume_file.name,
            resume_file.getvalue(),
            resume_file.type or "application/octet-stream",
        )
    }
    data = {
        "user_id": user_id,
        "target_role": target_role,
        "target_company": target_company or "",
    }
    resp = requests.post(
        f"{BACKEND_URL}/upload_resume",
        data=data,
        files=files,
        timeout=120,
    )
    try:
        resp.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        raise RuntimeError(f"{exc}\n{resp.text}") from exc
    return resp.json()


def get_interview_question(
    session_id: str,
    user_id: str,
    conversation_history: List[Dict[str, str]],
    question_number: int,
) -> Dict[str, Any]:
    resp = requests.post(
        f"{BACKEND_URL}/interview_question",
        json={
            "session_id": session_id,
            "user_id": user_id,
            "conversation_history": conversation_history,
            "question_number": question_number,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def evaluate_answer(
    session_id: str,
    user_id: str,
    question: str,
    answer: str,
    question_type: str,
    conversation_history: List[Dict[str, str]],
) -> Dict[str, Any]:
    resp = requests.post(
        f"{BACKEND_URL}/evaluate_answer",
        json={
            "session_id": session_id,
            "user_id": user_id,
            "question": question,
            "answer": answer,
            "question_type": question_type,
            "conversation_history": conversation_history,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def final_interview_feedback(
    session_id: str,
    user_id: str,
    conversation_history: List[Dict[str, str]],
    all_scores: List[float],
) -> Dict[str, Any]:
    resp = requests.post(
        f"{BACKEND_URL}/final_interview_feedback",
        json={
            "session_id": session_id,
            "user_id": user_id,
            "conversation_history": conversation_history,
            "all_scores": all_scores,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def save_interview_to_memory(
    session_id: str,
    user_id: str,
    company_name: str,
    role: str,
    overall_score: float,
    strengths: List[str],
    weak_points: List[str],
    recommended_topics: List[str],
    interview_summary: str,
) -> Dict[str, Any]:
    resp = requests.post(
        f"{BACKEND_URL}/save_interview_to_memory",
        json={
            "session_id": session_id,
            "user_id": user_id,
            "company_name": company_name,
            "role": role,
            "overall_score": overall_score,
            "strengths": strengths,
            "weak_points": weak_points,
            "recommended_topics": recommended_topics,
            "interview_summary": interview_summary,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def reset_resume_interview_state() -> None:
    st.session_state.resume_session_id = None
    st.session_state.resume_data = None
    st.session_state.target_role = ""
    st.session_state.target_company = ""
    st.session_state.conversation_history = []
    st.session_state.current_question = None
    st.session_state.question_number = 1
    st.session_state.all_scores = []
    st.session_state.interview_active = False
    st.session_state.interview_complete = False
    st.session_state.final_feedback = None
    st.session_state.resume_answer = ""
    st.session_state.saved_to_memory = False


if "resume_session_id" not in st.session_state:
    reset_resume_interview_state()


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

tab_chat, tab_revision, tab_graph, tab_roadmap, tab_resume = st.tabs(["Chat", "Revision Advice", "Graph View", "Roadmap", "Resume Interview"])

with tab_chat:
    if not check_backend_alive(BACKEND_URL):
        st.error(
            "Backend is not running. Please start it with: uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000"
        )
        st.stop()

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
    if not check_backend_alive(BACKEND_URL):
        st.error(
            "Backend is not running. Please start it with: uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000"
        )
        st.stop()

    st.subheader("What should I revise?")
    if st.button("Get personalized revision advice", disabled=not bool(user_id)):
        try:
            result = get_revision_advice(user_id=user_id)
            st.markdown(f"Retrieval completed in {result['retrieval_time_ms']:.2f} ms")
            if "llm_time_ms" in result:
                st.markdown(f"LLM completed in {result['llm_time_ms']:.2f} ms")
            st.markdown("### Answer")
            st.write(result["answer"])

            st.markdown("### Citations (graph nodes)")
            st.json(result["citations"])
        except Exception as e:  # pragma: no cover - UI guard
            st.error(f"Error: {e}")

with tab_graph:
    if not check_backend_alive(BACKEND_URL):
        st.error(
            "Backend is not running. Please start it with: uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000"
        )
        st.stop()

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

with tab_roadmap:
    if not check_backend_alive(BACKEND_URL):
        st.error(
            "Backend is not running. Please start it with: uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000"
        )
        st.stop()

    st.subheader("Company-Specific Interview Roadmap")

    company_name = st.text_input("Company name", value="Google")
    role = st.text_input("Role", value="Software Engineer")
    days_left = st.number_input(
        "Days left until interview",
        min_value=1,
        max_value=90,
        value=14,
    )

    if st.button("Generate Roadmap", type="primary", disabled=not bool(user_id and company_name and role)):
        try:
            response = generate_roadmap(
                user_id=user_id,
                company_name=company_name.strip(),
                role=role.strip(),
                days_left=int(days_left),
            )
            st.success("Roadmap generated!")
            if not response["weak_points_used"]:
                st.info("No recorded weak points were found for this user. Generating a company-specific roadmap without personalization.")
            st.caption(f"Retrieved {len(response['weak_points_used'])} weak points from your history")
            st.caption(
                f"LLM latency: {response['llm_latency_ms']:.0f}ms | Retrieval latency: {response['retrieval_latency_ms']:.0f}ms"
            )
            with st.expander("Roadmap"):
                st.markdown(response["roadmap"])
        except Exception as e:  # pragma: no cover - UI guard
            st.error(f"Error: {e}")

with tab_resume:
    if not check_backend_alive(BACKEND_URL):
        st.error(
            "Backend is not running. Please start it with: uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000"
        )
        st.stop()

    st.subheader("Resume-Based Interview Simulator")

    if not st.session_state.interview_active and not st.session_state.interview_complete:
        st.text_input("Target role", key="resume_target_role", value=st.session_state.target_role)
        st.text_input("Target company", key="resume_target_company", value=st.session_state.target_company)
        resume_file = st.file_uploader("Upload your Resume", type=["pdf", "txt", "docx"])

        analyze_disabled = not bool(
            user_id and st.session_state.resume_target_role.strip() and resume_file
        )

        if st.button("Analyze Resume & Start Interview", type="primary", disabled=analyze_disabled):
            try:
                response = upload_resume(
                    user_id=user_id,
                    target_role=st.session_state.resume_target_role.strip(),
                    target_company=st.session_state.resume_target_company.strip(),
                    resume_file=resume_file,
                )
                st.session_state.resume_session_id = response["session_id"]
                st.session_state.resume_data = response
                st.session_state.target_role = st.session_state.resume_target_role.strip()
                st.session_state.target_company = st.session_state.resume_target_company.strip()
                st.session_state.interview_active = True
                st.session_state.interview_complete = False
                st.session_state.conversation_history = []
                st.session_state.all_scores = []
                st.session_state.question_number = 1
                question = get_interview_question(
                    session_id=st.session_state.resume_session_id,
                    user_id=user_id,
                    conversation_history=st.session_state.conversation_history,
                    question_number=1,
                )
                st.session_state.current_question = question
                st.success("Resume analyzed! Your interview is ready.")
            except Exception as e:  # pragma: no cover - UI guard
                st.error(f"Error: {e}")

    elif st.session_state.interview_active and not st.session_state.interview_complete:
        summary = st.session_state.resume_data or {}
        with st.expander("Resume summary", expanded=True):
            st.markdown(f"**Name:** {summary.get('candidate_name', 'Unknown')}")
            st.markdown(f"**Target role:** {st.session_state.target_role or 'Unknown'}")
            st.markdown(f"**Target company:** {st.session_state.target_company or 'Unknown'}")
            st.markdown(f"**Skills:** {', '.join(summary.get('skills', [])) or 'None'}")
            st.markdown(f"**Projects:** {len(summary.get('projects', []))}")
            st.markdown(f"**Experience years:** {summary.get('total_experience_years', 0.0)}")
            st.markdown(f"**Summary:** {summary.get('resume_summary', '')}")
            if summary.get('storage_saved') is False:
                st.warning("Resume parsed successfully, but storing to Neo4j failed. The interview can still continue.")
                if summary.get('storage_error'):
                    st.caption(f"Storage error: {summary['storage_error']}")

        st.markdown("### Interview chat")
        for message in st.session_state.conversation_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        current_question = st.session_state.current_question
        if current_question:
            st.info(f"Question {current_question['question_number']}: {current_question['question']}")
        else:
            st.info("The final question has been answered. Click End Interview & Get Full Feedback.")

        st.text_area(
            "Your answer",
            value=st.session_state.resume_answer,
            key="resume_answer",
            height=160,
        )

        submit_disabled = not bool(
            st.session_state.resume_answer.strip() and current_question
        )
        if st.button("Submit Answer", type="primary", disabled=submit_disabled):
            try:
                answer_text = st.session_state.resume_answer.strip()
                question_text = current_question["question"]
                question_type = current_question["question_type"]
                st.session_state.conversation_history.append(
                    {"role": "assistant", "content": question_text}
                )
                st.session_state.conversation_history.append(
                    {"role": "user", "content": answer_text}
                )
                evaluation = evaluate_answer(
                    session_id=st.session_state.resume_session_id,
                    user_id=user_id,
                    question=question_text,
                    answer=answer_text,
                    question_type=question_type,
                    conversation_history=st.session_state.conversation_history,
                )
                st.session_state.conversation_history.append(
                    {"role": "assistant", "content": evaluation["feedback"]}
                )
                st.session_state.all_scores.append(float(evaluation["score"]))
                st.session_state.resume_answer = ""

                if current_question["is_final_question"]:
                    st.session_state.current_question = None
                else:
                    st.session_state.question_number += 1
                    next_question = get_interview_question(
                        session_id=st.session_state.resume_session_id,
                        user_id=user_id,
                        conversation_history=st.session_state.conversation_history,
                        question_number=st.session_state.question_number,
                    )
                    st.session_state.current_question = next_question
                st.experimental_rerun()
            except Exception as e:  # pragma: no cover - UI guard
                st.error(f"Error: {e}")

        if st.button("End Interview & Get Full Feedback", disabled=not bool(st.session_state.resume_session_id)):
            try:
                feedback = final_interview_feedback(
                    session_id=st.session_state.resume_session_id,
                    user_id=user_id,
                    conversation_history=st.session_state.conversation_history,
                    all_scores=st.session_state.all_scores,
                )
                st.session_state.final_feedback = feedback
                st.session_state.interview_complete = True
                st.session_state.interview_active = False
            except Exception as e:  # pragma: no cover - UI guard
                st.error(f"Error: {e}")

    elif st.session_state.interview_complete:
        feedback = st.session_state.final_feedback or {}
        st.markdown("### Final interview feedback")
        st.metric("Overall score", f"{feedback.get('overall_score', 0.0):.1f}/10")
        st.markdown(f"**Summary:** {feedback.get('overall_feedback', '')}")
        st.markdown("**Top strengths:**")
        for item in feedback.get("top_strengths", []):
            st.write(f"- {item}")
        st.markdown("**Top weak areas:**")
        for item in feedback.get("top_weak_areas", []):
            st.write(f"- {item}")
        st.markdown("**Recommended topics:**")
        for item in feedback.get("recommended_topics", []):
            st.write(f"- {item}")

        if not st.session_state.saved_to_memory:
            if st.button("Save to Memory", type="primary"):
                try:
                    response = save_interview_to_memory(
                        session_id=st.session_state.resume_session_id,
                        user_id=user_id,
                        company_name=st.session_state.target_company or "Unknown",
                        role=st.session_state.target_role or "Unknown",
                        overall_score=float(feedback.get("overall_score", 0.0)),
                        strengths=feedback.get("top_strengths", []),
                        weak_points=feedback.get("top_weak_areas", []),
                        recommended_topics=feedback.get("recommended_topics", []),
                        interview_summary=feedback.get("interview_summary", ""),
                    )
                    st.session_state.saved_to_memory = True
                    st.success(f"Saved to memory ({response.get('nodes_created', 0)} nodes created)")
                except Exception as e:  # pragma: no cover - UI guard
                    st.error(f"Error: {e}")
        else:
            st.success("Interview results saved to memory.")

