import json
import logging
from pathlib import Path
from types import SimpleNamespace

import fitz
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from rag.pipeline import (
    EmbeddingManager,
    VectorStore,
    RAGRetriever,
    build_llm,
    delete_session_store,
    get_session_store,
)

from rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    SEMANTIC_CACHE_THRESHOLD,
    VECTOR_STORE_DIR,
)

from rag.agent.graph import build_agentic_rag_graph
from backend.chat_memory import ChatMemory


# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
)

logger = logging.getLogger(__name__)


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Personal RAG API",
    description="RAG API for personal notes and documents",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# REQUEST MODEL
# =========================================================

class LLMConfig(BaseModel):
    provider: str = "ollama"  # gemini | openai | openai_compatible | ollama
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"
    llm_config: Optional[LLMConfig] = None


# =========================================================
# INITIALIZE RAG COMPONENTS
# =========================================================

logger.info("Loading embedding model...")

embedder = EmbeddingManager()

logger.info("Loading vector store...")

store = VectorStore(
    collection_name=COLLECTION_NAME,
    persist_directory=VECTOR_STORE_DIR,
)

logger.info("Creating retriever...")

retriever = RAGRetriever(
    vector_store=store,
    embedding_manager=embedder,
)


# =========================================================
# INITIALIZE LLM
# =========================================================

llm = build_llm(backend="ollama", temperature=0.0)


# =========================================================
# INITIALIZE MEMORY & AGENT GRAPH
# =========================================================

memory = ChatMemory()

logger.info("Building Agentic RAG graph...")
agent_app = build_agentic_rag_graph(retriever=retriever, llm=llm)


def _resolve_llm(llm_config: Optional[LLMConfig]):
    if llm_config is None:
        return llm
    return build_llm(
        backend=llm_config.provider,
        temperature=0.0,
        api_key=llm_config.api_key or None,
        base_url=llm_config.base_url or None,
        model=llm_config.model or None,
    )



# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/")
def root():
    return {
        "message": "Intelli Docs RAG API is running"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "vector_store_documents": store.collection.count(),
    }

# =========================================================
# SESSION ENDPOINTS
# =========================================================

@app.get("/sessions")
def get_sessions():
    return memory.get_all_sessions()

@app.get("/sessions/{session_id}/documents")
def get_session_documents(session_id: str):
    return {"documents": memory.get_documents(session_id)}

@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    memory.delete_session(session_id)
    delete_session_store(session_id)
    return {"status": "deleted", "session_id": session_id}

@app.post("/sessions/{session_id}/upload")
async def upload_session_document(session_id: str, file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    filename = file.filename or "document.pdf"
    suffix = Path(filename).suffix.lower()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    docs = []
    if suffix == ".pdf":
        pdf = fitz.open(stream=content, filetype="pdf")
        try:
            for page_idx, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if not text:
                    continue
                for chunk in splitter.split_text(text):
                    docs.append(
                        SimpleNamespace(
                            page_content=chunk,
                            metadata={"filename": filename, "page_no": page_idx},
                        )
                    )
        finally:
            pdf.close()
    else:
        text = content.decode("utf-8", errors="ignore").strip()
        for chunk in splitter.split_text(text):
            docs.append(
                SimpleNamespace(
                    page_content=chunk,
                    metadata={"filename": filename},
                )
            )

    if not docs:
        raise HTTPException(status_code=422, detail="No text extracted from document.")

    embeddings = embedder.embed([d.page_content for d in docs])
    session_store = get_session_store(session_id)
    session_store.add_documents(docs, embeddings)

    memory.ensure_session(session_id, filename)
    memory.add_document_record(session_id, filename, len(docs))
    memory.invalidate_cache(session_id)

    return {"filename": filename, "chunk_count": len(docs)}

@app.get("/chat/{session_id}/history")
def get_chat_history(session_id: str):
    history = memory.get_history(session_id)
    return {"history": history}

# =========================================================
# CHAT ENDPOINT
# =========================================================

@app.post("/chat")
def chat(request: ChatRequest):

    # -----------------------------------------------------
    # 1. Clean and validate question
    # -----------------------------------------------------

    question = request.question.strip()

    if not question:

        return {
            "error": "Question cannot be empty."
        }

    logger.info(
        "Received question: %s",
        question
    )

    # -----------------------------------------------------
    # 1.5 Handle session registration
    # -----------------------------------------------------

    session_id = request.session_id
    memory.ensure_session(session_id, question)

    # -----------------------------------------------------
    # 1.6 Handle generic greetings
    # -----------------------------------------------------
    
    greetings = {"hi", "hello", "hey", "greetings", "good morning", "good evening", "howdy", "sup"}
    if question.lower() in greetings:
        answer = "Hello! I am your Intelli Docs assistant. How can I help you with your documents today?"
        
        # Store conversation history
        memory.add_message(role="user", content=question, session_id=session_id)
        memory.add_message(role="assistant", content=answer, session_id=session_id)
        
        return {
            "question": question,
            "answer": answer,
            "sources": [],
            "from_cache": False,
        }

    # -----------------------------------------------------
    # 2. Check Redis semantic cache
    # -----------------------------------------------------

    query_embedding = None
    try:
        emb = embedder.embed([question])[0]
        query_embedding = emb.tolist() if hasattr(emb, "tolist") else list(emb)
    except Exception:
        query_embedding = None

    cached_response = memory.get_cached_answer(
        question,
        session_id,
        query_embedding=query_embedding,
        threshold=SEMANTIC_CACHE_THRESHOLD,
    )

    if cached_response is not None:

        logger.info(
            "Cache hit. Returning cached response."
        )

        return {
            **cached_response,
            "from_cache": True,
        }

    logger.info(
        "Cache miss. Running RAG pipeline."
    )

    # -----------------------------------------------------
    # 3. Invoke Agent Graph (per-session vector store)
    # -----------------------------------------------------

    session_store = get_session_store(session_id)
    session_retriever = RAGRetriever(vector_store=session_store, embedding_manager=embedder)
    active_llm = _resolve_llm(request.llm_config)
    session_agent = build_agentic_rag_graph(retriever=session_retriever, llm=active_llm)

    recent_history = memory.get_recent_history_formatted(session_id=session_id)

    initial_state = {
        "question": question,
        "session_id": session_id,
        "history": recent_history,
        "standalone_query": question,
        "tool_choice": None,
        "tool_output": None,
        "documents": [],
        "retrieval_retry_count": 0,
        "hallucination_retry_count": 0,
        "is_relevant": False,
        "is_grounded": False,
        "final_answer": "",
        "sources": [],
    }

    final_state = session_agent.invoke(initial_state)

    answer = final_state.get("final_answer", "")
    sources = final_state.get("sources", [])

    agent_meta = {
        "standalone_query": final_state.get("standalone_query", question),
        "tool_choice": final_state.get("tool_choice"),
        "retrieval_retried": final_state.get("retrieval_retry_count", 0) > 0,
        "guard_passed": final_state.get("is_grounded", True),
    }

    # -----------------------------------------------------
    # 4. Create complete response object
    # -----------------------------------------------------

    result = {
        "question": question,
        "answer": answer,
        "sources": sources,
        "agent_metadata": agent_meta
    }

    # -----------------------------------------------------
    # 5. Store conversation history
    # -----------------------------------------------------

    memory.add_message(
        role="user",
        content=question,
        session_id=session_id,
    )

    memory.add_message(
        role="assistant",
        content=answer,
        session_id=session_id,
    )

    # -----------------------------------------------------
    # 6. Store complete response in Redis cache
    # -----------------------------------------------------

    memory.cache_answer(
        question=question,
        response=result,
        session_id=session_id,
        query_embedding=query_embedding,
    )

    logger.info(
        "Answer generated and cached."
    )

    # -----------------------------------------------------
    # 7. Return response to frontend
    # -----------------------------------------------------

    return {
        **result,
        "from_cache": False,
    }


_NODE_LABELS = {
    "rewrite_query": "Rewriting query",
    "router": "Routing request",
    "search_notes": "Searching documents",
    "calculate": "Evaluating math",
    "list_docs": "Listing documents",
    "direct_answer": "Answering directly",
    "grade_retrieval": "Grading relevance",
    "reformulate_query": "Reformulating query",
    "generate_answer": "Generating answer",
    "hallucination_guard": "Verifying groundedness",
}


def _step_detail(node_name: str, update: dict) -> str:
    if node_name == "rewrite_query":
        return update.get("standalone_query", "")
    if node_name == "router":
        return f"tool: {update.get('tool_choice', 'search')}"
    if node_name == "search_notes":
        return f"{len(update.get('documents', []))} chunk(s) retrieved"
    if node_name == "grade_retrieval":
        return "relevant" if update.get("is_relevant") else "low relevance — retrying"
    if node_name == "reformulate_query":
        return update.get("standalone_query", "")
    if node_name == "hallucination_guard":
        return "grounded" if update.get("is_grounded") else "re-generating"
    if node_name == "list_docs":
        return f"{len(update.get('tool_output') or [])} document(s)"
    if node_name == "calculate":
        return str(update.get("tool_output", ""))
    return ""


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    question = request.question.strip()
    if not question:
        return {"error": "Question cannot be empty."}

    session_id = request.session_id
    memory.ensure_session(session_id, question)

    def event_stream():
        def sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n"

        greetings = {"hi", "hello", "hey", "greetings", "good morning", "good evening", "howdy", "sup"}
        if question.lower() in greetings:
            answer = "Hello! I am your Intelli Docs assistant. How can I help you with your documents today?"
            memory.add_message(role="user", content=question, session_id=session_id)
            memory.add_message(role="assistant", content=answer, session_id=session_id)
            yield sse("step", {"node": "fast_path", "label": "Greeting detected", "detail": "instant reply"})
            yield sse("done", {"question": question, "answer": answer, "sources": [], "from_cache": False})
            return

        query_embedding = None
        try:
            emb = embedder.embed([question])[0]
            query_embedding = emb.tolist() if hasattr(emb, "tolist") else list(emb)
        except Exception:
            query_embedding = None

        cached_response = memory.get_cached_answer(
            question,
            session_id,
            query_embedding=query_embedding,
            threshold=SEMANTIC_CACHE_THRESHOLD,
        )
        if cached_response is not None:
            yield sse("step", {"node": "cache", "label": "Semantic cache hit", "detail": "loaded from Redis"})
            yield sse("done", {**cached_response, "from_cache": True})
            return

        recent_history = memory.get_recent_history_formatted(session_id=session_id)
        initial_state = {
            "question": question,
            "session_id": session_id,
            "history": recent_history,
            "standalone_query": question,
            "tool_choice": None,
            "tool_output": None,
            "documents": [],
            "retrieval_retry_count": 0,
            "hallucination_retry_count": 0,
            "is_relevant": False,
            "is_grounded": False,
            "final_answer": "",
            "sources": [],
        }

        session_store = get_session_store(session_id)
        session_retriever = RAGRetriever(vector_store=session_store, embedding_manager=embedder)
        active_llm = _resolve_llm(request.llm_config)
        session_agent = build_agentic_rag_graph(retriever=session_retriever, llm=active_llm)

        final_state = dict(initial_state)
        try:
            for chunk in session_agent.stream(initial_state, stream_mode="updates"):
                for node_name, update in chunk.items():
                    if isinstance(update, dict):
                        final_state.update(update)
                        yield sse("step", {
                            "node": node_name,
                            "label": _NODE_LABELS.get(node_name, node_name),
                            "detail": _step_detail(node_name, update),
                        })

            answer = final_state.get("final_answer", "")
            sources = final_state.get("sources", [])
            agent_meta = {
                "standalone_query": final_state.get("standalone_query", question),
                "tool_choice": final_state.get("tool_choice"),
                "retrieval_retried": final_state.get("retrieval_retry_count", 0) > 0,
                "guard_passed": final_state.get("is_grounded", True),
            }
            result = {
                "question": question,
                "answer": answer,
                "sources": sources,
                "agent_metadata": agent_meta,
            }
            memory.add_message(role="user", content=question, session_id=session_id)
            memory.add_message(role="assistant", content=answer, session_id=session_id)
            memory.cache_answer(
                question=question,
                response=result,
                session_id=session_id,
                query_embedding=query_embedding,
            )
            yield sse("done", {**result, "from_cache": False})
        except Exception as exc:
            logger.exception("Streaming chat failed")
            yield sse("error", {"error": str(exc)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")