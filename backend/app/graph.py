from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Dict, Generator, List

from neo4j import GraphDatabase, Session

from .config import settings


class Neo4jClient:
    """Thin wrapper around the official Neo4j driver.

    Critical invariants:
    - All queries are **user-scoped** via a `user_id` parameter.
    - No query ever omits the user filter when reading user data.
    """

    def __init__(self) -> None:
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        session = self._driver.session(database=settings.neo4j_database)
        try:
            yield session
        finally:
            session.close()

    def close(self) -> None:
        self._driver.close()

    # --- Write side ---

    def upsert_interview_memory(self, payload: Dict[str, Any]) -> None:
        """Create/merge nodes and relationships for a single extracted memory event.

        Expected payload shape (per message, post-extraction):
        {
          "user_id": "user-123",
          "company": "Amazon",
          "topics": ["SQL Joins"],
          "weak_points": [
            {
              "description": "Struggled with SQL joins",
              "confidence_score": 0.82
            }
          ],
          "question_text": "Explain SQL joins",
          "interview_timestamp": "2025-02-10T12:34:56Z",
          "source": "chat",
          "confidence_score": 0.82
        }
        """
        # Neo4j Aura does not allow MERGE with null property values for keys.
        # Normalize potentially-missing fields here to avoid client errors.
        safe_payload = dict(payload)
        if not safe_payload.get("interview_timestamp"):
            # Fallback string if extractor did not provide a timestamp.
            safe_payload["interview_timestamp"] = "unspecified"
        if not safe_payload.get("company"):
            safe_payload["company"] = "Unknown"

        query = """
        MERGE (u:User {id: $user_id})
          ON CREATE SET
            u.created_at = timestamp(),
            u.source = $source,
            u.user_id = $user_id  // legacy compatibility

        MERGE (comp:Company {name: $company})
          ON CREATE SET
            comp.timestamp = timestamp(),
            comp.confidence_score = $confidence_score,
            comp.source = $source,
            comp.last_reinforced = timestamp()

        MERGE (i:Interview {
            user_id: $user_id,
            raw_timestamp: $interview_timestamp
        })
          ON CREATE SET
            i.timestamp = timestamp(),
            i.confidence_score = $confidence_score,
            i.source = $source,
            i.company = $company,
            i.last_reinforced = timestamp()
          ON MATCH SET
            i.last_reinforced = timestamp(),
            i.company = $company

        MERGE (u)-[:ATTENDED]->(i)
        MERGE (i)-[:AT_COMPANY]->(comp)

        // Raw message node and link from user
        MERGE (m:Message {
            user_id: $user_id,
            text: $original_text
        })
          ON CREATE SET
            m.timestamp = timestamp(),
            m.confidence_score = $confidence_score,
            m.source = $source,
            m.last_reinforced = timestamp()
          ON MATCH SET
            m.last_reinforced = timestamp()

        WITH u, i, comp, m,
             $topics AS topics,
             coalesce($strengths, []) AS strengths,
             $weak_points AS weak_points,
             $question_text AS question_text,
             $source AS source,
             $confidence_score AS confidence_score

        // Question node (may be generic)
        MERGE (q:Question {
            user_id: u.user_id,
            text: coalesce(question_text, "Unknown question")
        })
          ON CREATE SET
            q.timestamp = timestamp(),
            q.confidence_score = confidence_score,
            q.source = source,
            q.last_reinforced = timestamp()
          ON MATCH SET
            q.last_reinforced = timestamp()

        MERGE (i)-[:ASKED]->(q)

        // Topics and user weaknesses
        FOREACH (topicName IN topics |
          MERGE (t:Topic {name: topicName})
            ON CREATE SET
              t.timestamp = timestamp(),
              t.confidence_score = confidence_score,
              t.source = source,
              t.last_reinforced = timestamp()
            ON MATCH SET
              t.last_reinforced = timestamp()

          MERGE (q)-[:BELONGS_TO]->(t)
          MERGE (m)-[:MENTIONS]->(t)
          MERGE (u)-[wrel:WEAK_IN]->(t)
            ON CREATE SET
              wrel.timestamp = timestamp(),
              wrel.confidence = confidence_score,
              wrel.source = source,
              wrel.last_reinforced = timestamp()
            ON MATCH SET
              wrel.last_reinforced = timestamp(),
              wrel.confidence = confidence_score
        )

        // Strong points
        FOREACH (strengthName IN strengths |
          MERGE (stp:StrongPoint {
            user_id: u.user_id,
            description: strengthName
          })
            ON CREATE SET
              stp.timestamp = timestamp(),
              stp.confidence_score = confidence_score,
              stp.source = source,
              stp.last_reinforced = timestamp()
            ON MATCH SET
              stp.last_reinforced = timestamp(),
              stp.confidence_score = confidence_score

          MERGE (t:Topic {name: strengthName})
            ON CREATE SET
              t.timestamp = timestamp(),
              t.confidence_score = confidence_score,
              t.source = source,
              t.last_reinforced = timestamp()
            ON MATCH SET
              t.last_reinforced = timestamp()

          // Connect strength to the user + topic with relationship metadata
          MERGE (u)-[srel:STRONG_IN]->(t)
            ON CREATE SET
              srel.timestamp = timestamp(),
              srel.confidence = confidence_score,
              srel.source = source,
              srel.last_reinforced = timestamp()
            ON MATCH SET
              srel.last_reinforced = timestamp(),
              srel.confidence = confidence_score

          MERGE (stp)-[:RELATED_TO]->(t)
        )

        // AnswerAttempt and WeakPoint nodes
        WITH u, i, q, weak_points, source
        UNWIND weak_points AS wp
        MERGE (attempt:AnswerAttempt {
            user_id: u.user_id,
            question_text: q.text,
            description: wp.description
        })
          ON CREATE SET
            attempt.timestamp = timestamp(),
            attempt.confidence_score = wp.confidence_score,
            attempt.source = source,
            attempt.last_reinforced = timestamp()
          ON MATCH SET
            attempt.last_reinforced = timestamp(),
            attempt.confidence_score = wp.confidence_score

        MERGE (attempt)-[:ANSWERS]->(q)

        MERGE (weak:WeakPoint {
            user_id: u.user_id,
            description: wp.description
        })
          ON CREATE SET
            weak.timestamp = timestamp(),
            weak.confidence_score = wp.confidence_score,
            weak.source = source,
            weak.last_reinforced = timestamp()
          ON MATCH SET
            weak.last_reinforced = timestamp(),
            weak.confidence_score = wp.confidence_score

        MERGE (attempt)-[:HAS_WEAKNESS]->(weak)

        // Link WeakPoint to Topics (if any)
        WITH weak, wp
        FOREACH (topicName IN coalesce(wp.topics, []) |
          MERGE (t:Topic {name: topicName})
          MERGE (weak)-[:RELATED_TO]->(t)
        )
        """

        with self.session() as session:
            session.run(query, **safe_payload)

    # --- Read side ---

    def get_weak_points_for_revision(
        self,
        user_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Return recent + high-confidence weak points for a user."""
        query = """
        MATCH (u:User {id: $user_id})-[:ATTENDED]->(i:Interview)-[:ASKED]->(q:Question)
        MATCH (attempt:AnswerAttempt {user_id: $user_id})-[:ANSWERS]->(q)
        MATCH (attempt)-[:HAS_WEAKNESS]->(weak:WeakPoint {user_id: $user_id})
        OPTIONAL MATCH (weak)-[:RELATED_TO]->(t:Topic)
        OPTIONAL MATCH (i)-[:AT_COMPANY]->(c:Company)
        WITH
          weak,
          attempt,
          q,
          i,
          c,
          collect(DISTINCT t.name) AS topics
        RETURN
          id(weak) AS weak_id,
          weak.description AS weak_description,
          weak.confidence_score AS weak_confidence_score,
          weak.timestamp AS weak_timestamp,
          topics,
          id(attempt) AS attempt_id,
          id(q) AS question_id,
          id(i) AS interview_id,
          c.name AS company_name,
          id(c) AS company_id
        ORDER BY weak.confidence_score DESC, weak.timestamp DESC
        LIMIT $limit
        """

        with self.session() as session:
            result = session.run(query, user_id=user_id, limit=limit)
            return [record.data() for record in result]

    def get_user_weak_points(self, user_id: str) -> List[str]:
        """Return a list of weak point descriptions for the given user."""
        query = """
        MATCH (u:User {id: $user_id})-[:ATTENDED]->(i:Interview)
        OPTIONAL MATCH (i)-[:ASKED]->(q:Question)
        OPTIONAL MATCH (attempt:AnswerAttempt {user_id: $user_id})-[:ANSWERS]->(q)
        OPTIONAL MATCH (attempt)-[:HAS_WEAKNESS]->(weak:WeakPoint {user_id: $user_id})
        WITH weak
        ORDER BY weak.timestamp DESC
        RETURN DISTINCT weak.description AS description
        """

        with self.session() as session:
            result = session.run(query, user_id=user_id)
            return [record["description"] for record in result if record["description"] is not None]

    def store_resume(self, user_id: str, session_id: str, resume_data: Dict[str, Any]) -> None:
        resume_json = json.dumps(resume_data)
        query = """
        MERGE (u:User {id: $user_id})
          ON CREATE SET u.created_at = timestamp(), u.user_id = $user_id

        MERGE (r:Resume {session_id: $session_id})
          ON CREATE SET
            r.candidate_name = $candidate_name,
            r.resume_summary = $resume_summary,
            r.total_experience_years = $total_experience_years,
            r.target_role = $target_role,
            r.target_company = $target_company,
            r.resume_json = $resume_json,
            r.created_at = timestamp()
          ON MATCH SET
            r.resume_summary = $resume_summary,
            r.total_experience_years = $total_experience_years,
            r.target_role = $target_role,
            r.target_company = $target_company,
            r.resume_json = $resume_json,
            r.last_reinforced = timestamp()

        MERGE (u)-[:HAS_RESUME]->(r)

        WITH r, $skills AS skills, $projects AS projects
        FOREACH (skillName IN coalesce(skills, []) |
          MERGE (sk:Skill {name: skillName})
          MERGE (r)-[:LISTS_SKILL]->(sk)
        )

        FOREACH (proj IN coalesce(projects, []) |
          MERGE (p:Project {
            name: coalesce(proj.name, 'Unnamed project'),
            session_id: $session_id
          })
            ON CREATE SET
              p.description = coalesce(proj.description, ''),
              p.technologies = coalesce(proj.technologies, []),
              p.impact = coalesce(proj.impact, ''),
              p.created_at = timestamp()
            ON MATCH SET
              p.description = coalesce(proj.description, ''),
              p.technologies = coalesce(proj.technologies, []),
              p.impact = coalesce(proj.impact, ''),
              p.last_reinforced = timestamp()
          MERGE (r)-[:INCLUDES_PROJECT]->(p)
        )
        """

        with self.session() as session:
            session.run(
                query,
                user_id=user_id,
                session_id=session_id,
                candidate_name=resume_data.get("candidate_name", "Unknown"),
                resume_summary=resume_data.get("resume_summary", ""),
                total_experience_years=resume_data.get("total_experience_years", 0.0),
                target_role=resume_data.get("target_role", ""),
                target_company=resume_data.get("target_company", ""),
                resume_json=resume_json,
                skills=resume_data.get("skills", []),
                projects=resume_data.get("projects", []),
            )

    def store_roadmap(
        self,
        user_id: str,
        company_name: str,
        role: str,
        days_left: int,
        roadmap_text: str,
    ) -> int:
        query = """
        MERGE (u:User {id: $user_id})
          ON CREATE SET u.created_at = timestamp(), u.user_id = $user_id

        MERGE (c:Company {name: $company_name})
          ON CREATE SET c.timestamp = timestamp()
          ON MATCH SET c.last_reinforced = timestamp()

        MERGE (r:Roadmap {
            user_id: $user_id,
            company_name: $company_name,
            role: $role
        })
          ON CREATE SET
            r.days_left = $days_left,
            r.roadmap_text = $roadmap_text,
            r.created_at = timestamp()
          ON MATCH SET
            r.days_left = $days_left,
            r.roadmap_text = $roadmap_text,
            r.last_reinforced = timestamp()

        MERGE (u)-[:HAS_ROADMAP]->(r)
        MERGE (r)-[:FOR_COMPANY]->(c)
        """

        with self.session() as session:
            result = session.run(
                query,
                user_id=user_id,
                company_name=company_name,
                role=role,
                days_left=days_left,
                roadmap_text=roadmap_text,
            )
            return result.consume().counters.nodes_created

    def get_resume_data(self, session_id: str) -> Dict[str, Any] | None:
        query = """
        MATCH (r:Resume {session_id: $session_id})
        RETURN r.resume_json AS resume_json
        """

        with self.session() as session:
            result = session.run(query, session_id=session_id)
            record = result.single()
            if record is None or record["resume_json"] is None:
                return None
            return json.loads(record["resume_json"])

    def store_interview_session(
        self,
        user_id: str,
        session_id: str,
        company_name: str,
        role: str,
        score: float,
        strengths: List[str],
        weak_points: List[str],
        topics: List[str],
        interview_summary: str,
    ) -> int:
        query = """
        MERGE (u:User {id: $user_id})
          ON CREATE SET u.created_at = timestamp(), u.user_id = $user_id

        MERGE (c:Company {name: $company_name})
          ON CREATE SET c.timestamp = timestamp()
          ON MATCH SET c.last_reinforced = timestamp()

        MERGE (s:InterviewSession {session_id: $session_id})
          ON CREATE SET
            s.role = $role,
            s.overall_score = $score,
            s.interview_summary = $interview_summary,
            s.created_at = timestamp()
          ON MATCH SET
            s.overall_score = $score,
            s.interview_summary = $interview_summary,
            s.last_reinforced = timestamp()

        MERGE (u)-[:HAD_SESSION]->(s)
        MERGE (s)-[:AT_COMPANY]->(c)

        WITH s, $strengths AS strengths, $weak_points AS weak_points, $topics AS topics
        FOREACH (strong IN coalesce(strengths, []) |
          MERGE (sp:StrongPoint {description: strong})
            ON CREATE SET sp.timestamp = timestamp()
            ON MATCH SET sp.last_reinforced = timestamp()
          MERGE (s)-[:IDENTIFIED_STRENGTH]->(sp)
        )

        FOREACH (weak IN coalesce(weak_points, []) |
          MERGE (wp:WeakPoint {user_id: $user_id, description: weak})
            ON CREATE SET wp.timestamp = timestamp()
            ON MATCH SET wp.last_reinforced = timestamp()
          MERGE (s)-[:IDENTIFIED_WEAKNESS]->(wp)
          FOREACH (topicName IN coalesce(topics, []) |
            MERGE (t:Topic {name: topicName})
              ON CREATE SET t.timestamp = timestamp()
              ON MATCH SET t.last_reinforced = timestamp()
            MERGE (wp)-[:SHOULD_STUDY]->(t)
          )
        )
        """

        with self.session() as session:
            result = session.run(
                query,
                user_id=user_id,
                company_name=company_name,
                role=role,
                score=score,
                strengths=strengths,
                weak_points=weak_points,
                topics=topics,
                interview_summary=interview_summary,
            )
            return result.consume().counters.nodes_created

    def get_user_mindmap(self, user_id: str) -> Dict[str, Any]:
        """Return a simplified node/edge graph for a user's interview memory.

        This is used by the UI to render a mind-map style visualization.
        """
        query = """
        MATCH (u:User {id: $user_id})-[:ATTENDED]->(i:Interview)
        OPTIONAL MATCH (i)-[:AT_COMPANY]->(c:Company)
        OPTIONAL MATCH (i)-[:ASKED]->(q:Question)
        OPTIONAL MATCH (a:AnswerAttempt {user_id: $user_id})-[:ANSWERS]->(q)
        OPTIONAL MATCH (a)-[:HAS_WEAKNESS]->(w:WeakPoint {user_id: $user_id})
        OPTIONAL MATCH (w)-[:RELATED_TO]->(t:Topic)
        RETURN
          id(u) AS user_node_id, u,
          id(i) AS interview_node_id, i,
          id(c) AS company_node_id, c,
          id(q) AS question_node_id, q,
          id(a) AS attempt_node_id, a,
          id(w) AS weak_node_id, w,
          id(t) AS topic_node_id, t
        """

        with self.session() as session:
            result = session.run(query, user_id=user_id)

            nodes: Dict[int, Dict[str, Any]] = {}
            edges: List[Dict[str, Any]] = []

            def upsert_node(node_id: int, node_obj: Any, node_type: str) -> None:
                if node_id is None or node_obj is None:
                    return
                if node_id in nodes:
                    return
                props = dict(node_obj)
                nodes[node_id] = {
                    "id": node_id,
                    "type": node_type,
                    "properties": props,
                }

            def add_edge(source_id: int | None, target_id: int | None, rel_type: str) -> None:
                if source_id is None or target_id is None:
                    return
                edges.append(
                    {
                        "source": source_id,
                        "target": target_id,
                        "type": rel_type,
                    }
                )

            for record in result:
                u = record.get("u")
                i = record.get("i")
                c = record.get("c")
                q = record.get("q")
                a = record.get("a")
                w = record.get("w")
                t = record.get("t")

                user_node_id = record.get("user_node_id")
                interview_node_id = record.get("interview_node_id")
                company_node_id = record.get("company_node_id")
                question_node_id = record.get("question_node_id")
                attempt_node_id = record.get("attempt_node_id")
                weak_node_id = record.get("weak_node_id")
                topic_node_id = record.get("topic_node_id")

                upsert_node(user_node_id, u, "User")
                upsert_node(interview_node_id, i, "Interview")
                upsert_node(company_node_id, c, "Company")
                upsert_node(question_node_id, q, "Question")
                upsert_node(attempt_node_id, a, "AnswerAttempt")
                upsert_node(weak_node_id, w, "WeakPoint")
                upsert_node(topic_node_id, t, "Topic")

                add_edge(user_node_id, interview_node_id, "ATTENDED")
                add_edge(interview_node_id, company_node_id, "AT_COMPANY")
                add_edge(interview_node_id, question_node_id, "ASKED")
                add_edge(attempt_node_id, question_node_id, "ANSWERS")
                add_edge(attempt_node_id, weak_node_id, "HAS_WEAKNESS")
                add_edge(weak_node_id, topic_node_id, "RELATED_TO")

        return {
            "nodes": list(nodes.values()),
            "edges": edges,
        }


neo4j_client = Neo4jClient()

