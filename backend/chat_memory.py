import json
import math
from typing import Any, Dict, List, Optional

import redis

from backend.database import ChatDatabase


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class ChatMemory:
    """Durable SQLite storage for sessions/history + Redis semantic answer cache."""

    def __init__(
        self,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_db: int = 0,
        db: Optional[ChatDatabase] = None,
    ):
        self.db = db or ChatDatabase()
        self.redis = redis.Redis(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            decode_responses=True,
        )

    # =========================================================
    # SESSION MANAGEMENT
    # =========================================================

    def register_session(self, session_id: str, title: str):
        """Registers a new session with a title and timestamp."""
        self.db.upsert_session(session_id, title)

    def ensure_session(self, session_id: str, first_question: str) -> None:
        """Create a session title from the first question if new, or bump its timestamp."""
        existing = self.db.get_session(session_id)
        if not existing:
            words = first_question.split()
            title = " ".join(words[:5]) + ("..." if len(words) > 5 else "")
        else:
            title = existing["title"] or "New Chat"
        self.db.upsert_session(session_id, title)

    def get_all_sessions(self):
        """Returns all sessions sorted by most recent first."""
        return self.db.get_all_sessions()

    def delete_session(self, session_id: str) -> None:
        """Delete session, messages, document records, and its Redis semantic cache."""
        self.db.delete_session(session_id)
        self.invalidate_cache(session_id)

    def add_document_record(self, session_id: str, filename: str, chunk_count: int) -> None:
        self.db.add_document(session_id, filename, chunk_count)

    def get_documents(self, session_id: str) -> List[Dict[str, Any]]:
        return self.db.get_documents(session_id)

    # =========================================================
    # CONVERSATION MEMORY
    # =========================================================

    def add_message(self, role: str, content: str, session_id: str = "default"):
        """Stores one message in the conversation history of a session."""
        self.db.add_message(session_id, role, content)

    def get_history(self, session_id: str = "default"):
        """Returns the complete conversation history for a session."""
        return self.db.get_messages(session_id)

    def clear_history(self, session_id: str = "default"):
        """Deletes the current conversation history for a session."""
        self.db.clear_messages(session_id)

    def get_recent_history_formatted(
        self, session_id: str, max_turns: Optional[int] = None
    ) -> str:
        """Returns the last ``max_turns`` conversational turns as a formatted string."""
        if max_turns is None:
            from rag.config import HISTORY_WINDOW_TURNS
            max_turns = HISTORY_WINDOW_TURNS

        history = self.get_history(session_id)
        if not history:
            return ""

        recent = history[-(max_turns * 2):]
        lines: list[str] = []
        for msg in recent:
            role: str = msg.get("role", "")
            content: str = msg.get("content", "")
            if not role or not content:
                continue
            lines.append(f"{role.capitalize()}: {content}")

        return "\n".join(lines)

    # =========================================================
    # SEMANTIC RESPONSE CACHE (REDIS)
    # =========================================================

    def _semantic_cache_key(self, session_id: str) -> str:
        return f"chat:{session_id}:semantic_cache"

    def invalidate_cache(self, session_id: str) -> None:
        try:
            if self.redis is not None:
                self.redis.delete(self._semantic_cache_key(session_id))
        except Exception:
            pass

    def get_cached_answer(
        self,
        question: str,
        session_id: str = "default",
        query_embedding: Optional[List[float]] = None,
        threshold: float = 0.92,
    ):
        """Return a cached response when query_embedding is semantically similar (>= threshold)."""
        if self.redis is None or query_embedding is None:
            return None

        try:
            raw_entries = self.redis.lrange(self._semantic_cache_key(session_id), 0, -1)
        except Exception:
            return None

        best_score = -1.0
        best_response = None
        for raw in raw_entries:
            try:
                entry = json.loads(raw)
                score = _cosine_similarity(query_embedding, entry.get("embedding", []))
                if score >= threshold and score > best_score:
                    best_score = score
                    best_response = entry.get("response")
            except Exception:
                continue
        return best_response

    def cache_answer(
        self,
        question: str,
        response: dict,
        session_id: str = "default",
        query_embedding: Optional[List[float]] = None,
        ttl: int = 3600,
    ):
        """Cache a response with its question embedding for semantic lookup."""
        if self.redis is None or query_embedding is None:
            return
        try:
            key = self._semantic_cache_key(session_id)
            payload = json.dumps({
                "question": question,
                "embedding": query_embedding,
                "response": response,
            })
            self.redis.rpush(key, payload)
            self.redis.ltrim(key, -50, -1)
            self.redis.expire(key, ttl)
        except Exception:
            pass
