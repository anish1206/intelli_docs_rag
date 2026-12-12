import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch
import sys

# Mock out heavy components before importing server
sys.modules['langchain_ollama'] = MagicMock()
sys.modules['rag.pipeline'] = MagicMock()

# Import the memory instance first, and override its redis connection before tests run
from backend.server import memory, app
from backend.database import ChatDatabase
client = TestClient(app)

@pytest.fixture(autouse=True)
def override_memory_redis(fake_redis_client, tmp_path):
    memory.redis = fake_redis_client
    memory.db = ChatDatabase(tmp_path / "server_test.db")
    yield
    memory.redis = None

class TestServer:

    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_chat_greeting_fast_path(self):
        # A greeting should bypass LLM completely
        response = client.post("/chat", json={"question": "Hello", "session_id": "test-session"})
        
        assert response.status_code == 200
        data = response.json()
        assert data["from_cache"] is False
        assert "Hello!" in data["answer"]
        
        # Verify it was added to memory
        history = memory.get_history("test-session")
        assert len(history) == 2
        assert history[0]["content"] == "Hello"

    @patch("backend.server.get_session_store")
    @patch("backend.server.build_agentic_rag_graph")
    def test_chat_agent_graph_execution(self, mock_build_graph, mock_get_store):
        mock_agent_app = MagicMock()
        mock_build_graph.return_value = mock_agent_app
        mock_agent_app.invoke.return_value = {
            "final_answer": "This is an agentic answer.",
            "sources": [],
            "standalone_query": "What is agentic RAG?",
            "tool_choice": "search",
            "retrieval_retry_count": 1,
            "is_grounded": True
        }
        
        response = client.post("/chat", json={
            "question": "What is agentic RAG?", 
            "session_id": "agent-session"
        })
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["answer"] == "This is an agentic answer."
        assert data["from_cache"] is False
        assert "agent_metadata" in data
        
        meta = data["agent_metadata"]
        assert meta["tool_choice"] == "search"
        assert meta["retrieval_retried"] is True
        assert meta["guard_passed"] is True
        assert meta["standalone_query"] == "What is agentic RAG?"
        
    @patch("backend.server.embedder")
    @patch("backend.server.build_agentic_rag_graph")
    def test_chat_redis_cache_hit(self, mock_build_graph, mock_embedder):
        # Setup: seed the semantic cache with an embedding
        mock_embedder.embed.return_value = [[0.99, 0.05]]
        memory.cache_answer(
            question="What is cache?",
            response={
                "question": "What is cache?",
                "answer": "Cached answer.",
                "sources": [],
                "agent_metadata": {}
            },
            session_id="cache-session",
            query_embedding=[1.0, 0.0],
        )

        response = client.post("/chat", json={
            "question": "Explain how cache works",
            "session_id": "cache-session"
        })

        assert response.status_code == 200
        data = response.json()

        # Semantic similarity >= 0.92 should hit cache without invoking agent
        assert data["from_cache"] is True
        assert data["answer"] == "Cached answer."
        mock_build_graph.assert_not_called()

    @patch("backend.server.delete_session_store")
    def test_delete_session_clears_all_stores(self, mock_delete_store):
        memory.register_session("del-sess", "To Delete")
        memory.add_message("user", "hi", session_id="del-sess")
        memory.add_document_record("del-sess", "notes.pdf", 5)

        resp = client.delete("/sessions/del-sess")
        assert resp.status_code == 200
        assert resp.json()["status"] == "deleted"
        assert memory.get_history("del-sess") == []
        assert memory.get_documents("del-sess") == []
        mock_delete_store.assert_called_once_with("del-sess")
