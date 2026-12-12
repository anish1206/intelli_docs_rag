"""
rag/pipeline.py

Public surface
--------------
  EmbeddingManager  – loads SentenceTransformer, generates embeddings
  VectorStore       – ChromaDB wrapper; add_documents() for ingestion
  RAGRetriever      – query the store, re-rank, format context for LLM
  get_remote_llm    – helper to connect to Colab-hosted Ollama server
  ask()             – one-call RAG: retrieve → format → generate → return
  load_env()        – lightweight .env loader (no python-dotenv dependency)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from rag.config import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    GEMINI_MODEL,
    GEMINI_TEMPERATURE,
    MAX_CONTEXT_CHARS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TEMPERATURE,
    PROJECT_ROOT,
    RAG_PROMPT_TEMPLATE,
    SCORE_THRESHOLD,
    TOP_K,
    VECTOR_STORE_DIR,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_env(path: Path = PROJECT_ROOT / ".env") -> None:
    """
    Minimal .env loader — no third-party dependency required.
    Reads KEY=VALUE lines and calls os.environ.setdefault() for each.
    """
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_remote_llm(
    base_url: Optional[str] = None,
    model_name: str = "llama3.1:8b",
    temperature: float = 0.0,
    timeout: float = 60.0,
) -> Any:
    """
    Helper to instantiate a ChatOllama pointing to your Google Colab Tunnel.

    Parameters
    ----------
    base_url   : Tunnel URL from Colab (e.g. 'https://xxx.a.pinggy.link').
                 Defaults to OLLAMA_BASE_URL environment variable if not passed.
    model_name : Ollama model name running in Colab.
    """
    from langchain_ollama import ChatOllama

    load_env()
    target_url = base_url or os.getenv("OLLAMA_BASE_URL")

    if not target_url:
        raise ValueError(
            "No base_url provided! Set OLLAMA_BASE_URL in your .env file "
            "or pass base_url explicitly to get_remote_llm()."
        )

    logger.info("Connecting local pipeline to remote Colab LLM at %s", target_url)

    return ChatOllama(
        base_url=target_url,
        model=model_name,
        temperature=temperature,
        request_timeout=timeout,
    )


def build_llm(
    backend: Optional[str] = None,
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> Any:
    """Instantiate an LLM backend ('gemini', 'openai', 'openai_compatible', or 'ollama')."""
    load_env()
    selected = (backend or os.getenv("LLM_BACKEND", "gemini")).lower()

    if selected == "ollama":
        from langchain_ollama import ChatOllama

        temp = OLLAMA_TEMPERATURE if temperature is None else temperature
        target_model = model or OLLAMA_MODEL
        target_url = base_url or OLLAMA_BASE_URL
        logger.info("Using Ollama backend: %s @ %s", target_model, target_url)
        return ChatOllama(
            model=target_model,
            base_url=target_url,
            temperature=temp,
        )

    if selected in ("openai", "openai_compatible"):
        from langchain_openai import ChatOpenAI

        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key and selected == "openai":
            raise EnvironmentError("OPENAI_API_KEY is not set.")
        temp = 0.0 if temperature is None else temperature
        target_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        kwargs: Dict[str, Any] = {
            "model": target_model,
            "temperature": temp,
            "api_key": resolved_key or "not-needed",
        }
        if base_url:
            kwargs["base_url"] = base_url
        logger.info("Using %s backend: %s", selected, target_model)
        return ChatOpenAI(**kwargs)

    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to your .env or set the env var."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    temp = GEMINI_TEMPERATURE if temperature is None else temperature
    target_model = model or GEMINI_MODEL
    logger.info("Using Gemini backend: %s", target_model)
    return ChatGoogleGenerativeAI(
        model=target_model,
        temperature=temp,
        api_key=resolved_key,
    )


def extract_doc_text(doc: Any) -> str:
    """Extract plain text from a LangChain Document, retriever dict, or string."""
    if hasattr(doc, "page_content"):
        return doc.page_content
    if isinstance(doc, dict):
        return doc.get("content") or doc.get("page_content") or str(doc)
    return str(doc)


def session_collection_name(session_id: str) -> str:
    """Build a valid ChromaDB collection name for a chat session."""
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id).strip("_-") or "default"
    return f"session_{safe}"[:63]


def get_session_store(
    session_id: str,
    persist_directory: str | Path = VECTOR_STORE_DIR,
) -> "VectorStore":
    """Return an isolated ChromaDB VectorStore for the given session (starts empty)."""
    return VectorStore(
        collection_name=session_collection_name(session_id),
        persist_directory=persist_directory,
    )


def delete_session_store(
    session_id: str,
    persist_directory: str | Path = VECTOR_STORE_DIR,
) -> None:
    """Delete a session's ChromaDB collection if it exists."""
    import chromadb

    os.makedirs(str(persist_directory), exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_directory))
    name = session_collection_name(session_id)
    try:
        client.delete_collection(name=name)
        logger.info("Deleted ChromaDB collection '%s'.", name)
    except Exception:
        logger.debug("Collection '%s' not found during delete.", name)


# ---------------------------------------------------------------------------
# EmbeddingManager
# ---------------------------------------------------------------------------

class EmbeddingManager:
    """
    Loads a SentenceTransformer model and generates dense embeddings.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer  # lazy import

        self.model_name = model_name
        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        logger.info(
            "Embedding model ready. Dimension: %d",
            self.model.get_sentence_embedding_dimension(),
        )

    def embed(self, texts: List[str], show_progress_bar: bool = False) -> np.ndarray:
        """Return a (len(texts), dim) float32 ndarray."""
        if not self.model:
            raise RuntimeError("Embedding model is not loaded.")
        return self.model.encode(texts, show_progress_bar=show_progress_bar)

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Alias for :meth:`embed` with a progress bar (notebook-friendly)."""
        return self.embed(texts, show_progress_bar=True)


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------

class VectorStore:
    """
    ChromaDB-backed persistent vector store.
    """

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        persist_directory: str | Path = VECTOR_STORE_DIR,
    ) -> None:
        import chromadb  # lazy import

        self.collection_name = collection_name
        self.persist_directory = str(persist_directory)

        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "description": "Document embeddings for RAG",
                "hnsw:space": "cosine",
            },
        )
        logger.info(
            "VectorStore ready. Collection '%s' — %d doc(s).",
            collection_name,
            self.collection.count(),
        )

    def add_documents(self, documents: List[Any], embeddings: np.ndarray) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings.")

        ids, metadatas, texts, emb_list = [], [], [], []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            ids.append(f"doc_{uuid.uuid4().hex[:8]}_{i}")
            texts.append(doc.page_content)
            emb_list.append(embedding.tolist())

            metadata: Dict[str, Any] = {}
            for key, value in doc.metadata.items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    metadata[key] = value
                elif key == "origin" and isinstance(value, dict):
                    metadata["filename"] = value.get("filename", "")
                elif key == "headings" and isinstance(value, list):
                    metadata["headings"] = ", ".join(value) if value else ""
                elif key == "dl_meta" and isinstance(value, dict):
                    doc_items = value.get("doc_items", [])
                    if doc_items:
                        prov = doc_items[0].get("prov", [])
                        if prov:
                            metadata["page_no"] = prov[0].get("page_no", 0)
                    metadata["dl_meta"] = json.dumps(value)
                else:
                    metadata[key] = json.dumps(value)

            metadata["doc_index"] = i
            metadata["content_length"] = len(doc.page_content)
            metadatas.append(metadata)

        self.collection.add(
            ids=ids,
            embeddings=emb_list,
            metadatas=metadatas,
            documents=texts,
        )
        logger.info(
            "Added %d documents. Total in collection: %d.",
            len(documents),
            self.collection.count(),
        )


# ---------------------------------------------------------------------------
# RAGRetriever
# ---------------------------------------------------------------------------

class RAGRetriever:
    """
    Query the vector store, re-rank results, and format context for the LLM.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_manager: EmbeddingManager,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K,
        score_threshold: float = SCORE_THRESHOLD,
        filter_metadata: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.embed([query])[0]

        query_params: Dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": top_k * 2,
        }
        if filter_metadata:
            query_params["where"] = filter_metadata

        try:
            results = self.vector_store.collection.query(**query_params)
        except Exception as exc:
            logger.error("Retrieval error: %s", exc)
            return []

        return self._process_and_rank(results, query, top_k, score_threshold)

    def _process_and_rank(
        self,
        results: Dict,
        query: str,
        top_k: int,
        score_threshold: float,
    ) -> List[Dict[str, Any]]:
        if not results["documents"] or not results["documents"][0]:
            return []

        docs_raw = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]
        ids = results["ids"][0]

        seen: set = set()
        ranked: List[Dict[str, Any]] = []

        for i, (doc_id, text, meta, dist) in enumerate(
            zip(ids, docs_raw, metas, distances)
        ):
            sim = 1.0 - float(dist)

            h = hash(text)
            if h in seen:
                continue
            seen.add(h)

            enhanced_score = self._enhanced_score(
                document=text,
                query=query,
                similarity_score=sim,
                metadata=meta,
            )

            if enhanced_score < score_threshold:
                continue

            ranked.append(
                {
                    "id": doc_id,
                    "content": text,
                    "metadata": meta,
                    "similarity_score": sim,
                    "enhanced_score": enhanced_score,
                    "distance": dist,
                    "rank": i + 1,
                    "similarity": sim,
                }
            )

        ranked.sort(key=lambda x: x["enhanced_score"], reverse=True)
        return ranked[:top_k]

    def _enhanced_score(
        self,
        document: str,
        query: str,
        similarity_score: float,
        metadata: Dict,
    ) -> float:
        score = similarity_score

        headings = metadata.get("headings", "")
        if headings:
            q_terms = set(query.lower().split())
            h_terms = set(headings.lower().split())
            overlap = len(q_terms & h_terms)
            if overlap > 0:
                score += 0.1 * overlap

        length = len(document)
        if length > 1000:
            score += 0.1
        elif length > 500:
            score += 0.05

        return min(score, 1.0)

    def format_context_for_llm(
        self,
        retrieved_docs: List[Dict[str, Any]],
        max_context_length: int = MAX_CONTEXT_CHARS,
    ) -> str:
        if not retrieved_docs:
            return "No relevant context found."

        parts: List[str] = []
        used = 0

        for doc in retrieved_docs:
            meta = doc["metadata"]
            filename = meta.get("filename") or meta.get("source_file", "Unknown")
            page_no = meta.get("page_no", "N/A")
            headings = meta.get("headings", "")

            header = f"[Source: {filename}"
            if page_no != "N/A":
                header += f", Page {page_no}"
            if headings:
                header += f", Section: {headings}"
            header += "]"

            block = f"{header}\n{doc['content']}"
            if used + len(block) > max_context_length:
                break
            parts.append(block)
            used += len(block)

        context = "\n\n---\n\n".join(parts)
        return f"Context from {len(parts)} document(s):\n\n{context}"

    def format_context(
        self,
        docs: List[Dict],
        max_chars: int = MAX_CONTEXT_CHARS,
    ) -> str:
        return self.format_context_for_llm(docs, max_context_length=max_chars)


# ---------------------------------------------------------------------------
# ask() — one-call RAG entry point
# ---------------------------------------------------------------------------

def ask(
    query: str,
    retriever: RAGRetriever,
    llm: Any,
    top_k: int = TOP_K,
    max_context_length: int = MAX_CONTEXT_CHARS,
    filter_metadata: Optional[Dict] = None,
) -> str:
    docs = retriever.retrieve(
        query,
        top_k=top_k,
        filter_metadata=filter_metadata,
    )
    if not docs:
        return "I don't have enough relevant information to answer this question."

    context = retriever.format_context_for_llm(docs, max_context_length)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=query)
    response = llm.invoke(prompt)
    return response.content