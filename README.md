<div align="center">

  <img width="501" height="112" alt="IntelliDocs Logo" src="https://github.com/user-attachments/assets/245a3c4d-4707-48e3-931d-396c109c7555" />

An **Agentic RAG** system for querying your personal notes and documents — with multi-turn memory, tool calling, corrective retrieval, and hallucination guarding.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-000000?style=for-the-badge&logo=databricks&logoColor=FF3621)
![Docling](https://img.shields.io/badge/Docling-000000?style=for-the-badge&logo=ibm&logoColor=FFB800)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white)

</div>

---

## System Architecture
![alt text](docs/intellidocs-comprehensive-agentic-rag.png)

### Chat request flow
```mermaid
flowchart TB
    User(["User"]) --> UI["React + Vite chat UI"]
    UI <-->|"POST /chat/stream; SSE steps, done, errors"| API["FastAPI"]

    API --> Ensure["Create or update session"]
    Ensure --> Greeting{"Greeting?"}
    Greeting -->|Yes| GreetingReply["Save greeting messages<br/>return SSE done"]
    Greeting -->|No| QueryEmbedding["Create query embedding<br/>(best effort)"]
    QueryEmbedding --> Cache{"Redis semantic match?"}
    Cache -->|Hit| CachedReply["Return cache-hit step + answer"]
    Cache -->|Miss| History["Read recent history from SQLite"]
    History --> RunAgent["Run per-session LangGraph"]
    RunAgent --> Persist["Save messages to SQLite<br/>cache answer in Redis if embedding exists"]
```

### LangGraph execution
```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 75, "curve": "basis"}}}%%
flowchart TB
    Start(["Cache miss; recent history loaded"]) --> Rewrite["Rewrite query when history exists"]
    Rewrite --> Router{"Route intent"}
    Router -->|search| Search["Search current session collection<br/>top-K retrieval + reranking"]
    Router -->|calculate| Calculate["Calculate<br/>simpleeval + LLM extraction fallback"]
    Router -->|list_docs| ListDocs["List current session documents"]
    Router -->|direct| Direct["Answer directly with LLM"]

    Search --> Grade{"Relevant chunks?"}
    Grade -->|Low relevance; retries remain| Reformulate["Reformulate query"]
    Reformulate --> Search
    Grade -->|Relevant or retry limit reached| Generate["Generate answer from context"]
    Generate --> Guard{"Grounded answer?"}
    Guard -->|Not grounded; retries remain| Generate
    Guard -->|Grounded or retry limit reached| AgentResult(["Answer + sources"])

    Calculate --> AgentResult
    ListDocs --> AgentResult
    Direct --> AgentResult
    AgentResult --> Persist["Save messages to SQLite<br/>cache in Redis if embedding exists"]
```

### Session storage and uploads
```mermaid
%%{init: {"flowchart": {"nodeSpacing": 60, "rankSpacing": 75, "curve": "basis"}}}%%
flowchart LR
    UI["React + Vite"] -->|Upload to session| Upload["FastAPI upload endpoint"]
    Upload --> Extract["Extract document text<br/>PDF: PyMuPDF; other files: UTF-8"]
    Extract --> Split["Split into text chunks"]
    Split --> Embed["all-MiniLM-L6-v2 embeddings"]
    Embed -->|Add vectors| Chroma[("Persistent ChromaDB<br/>one collection per session")]

    Upload -->|Save document record| SQLite[("SQLite<br/>sessions, messages, document records")]
    Upload -->|Invalidate session cache| Redis[("Redis semantic answer cache")]
    Agent["Per-session search/list_docs"] <-->|Use this session's collection| Chroma
```

---

## Key Features

| Feature | Description |
|---|---|
| **Multi-Turn Memory** | Contextual query rewriter resolves pronouns and follow-ups using Redis conversation history |
| **Corrective RAG (CRAG)** | Grades retrieved chunks; automatically reformulates and retries the search if results are irrelevant |
| **Native Tool Calling** | Routes to `search_notes`, `calculate` (sandboxed math via `simpleeval`), or `list_docs` based on query intent |
| **Hallucination Guard** | Verifies generated answers are grounded in retrieved context before returning to the user |
| **Redis Answer Cache** | SHA-256 keyed per-session cache for instant responses on repeated queries |
| **Multi-Format Ingestion** | Docling-powered parsing for PDF, DOCX, PPTX, and TXT with memory-safe page-by-page streaming |
| **Semantic Retrieval** | `all-MiniLM-L6-v2` embeddings + ChromaDB cosine space with enhanced re-ranking |
| **React Web UI** | Multi-session sidebar, KaTeX math rendering, collapsible source citation cards |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Agentic Orchestration** | LangGraph `StateGraph` with conditional edges |
| **LLM** | Qwen 2.5:7b via Ollama on Google Colab + Cloudflare tunnel |
| **Embeddings** | `all-MiniLM-L6-v2` (SentenceTransformer, 384-dim) |
| **Vector Store** | ChromaDB (cosine distance space, persistent) |
| **Document Parsing** | Docling (OCR-off, memory-safe page streaming) |
| **Backend** | FastAPI + Uvicorn |
| **Memory & Cache** | Redis (session history + SHA-256 answer cache) |
| **Frontend** | React 18 + Vite + KaTeX |
| **Safe Math Eval** | `simpleeval` (zero arbitrary code execution) |
| **Testing** | pytest + fakeredis + pytest-mock (39 tests, 100% offline) |

---

## Quick Start

### Prerequisites
- Python 3.10+, Node.js 18+, Redis running on `localhost:6379`
- Ollama model accessible (local or via Colab tunnel) — set `OLLAMA_BASE_URL` in `.env`

### Install

```bash
git clone <repository-url>
cd inteli_docs_rag
python -m venv venv
venv\Scripts\activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # Edit OLLAMA_BASE_URL + GEMINI_API_KEY
cd frontend && npm install && cd ..
```

### Index Your Documents

```bash
# Place documents in data/pdf/, data/text/ or equivalent
python rebuild_vector_store.py          # Wipe & rebuild
python rebuild_vector_store.py --keep-existing  # Append mode
```

### Run

```bash
# Terminal 1 — Backend
uvicorn backend.server:app --reload

# Terminal 2 — Frontend
cd frontend && npm run dev
```

Open `http://localhost:5173` in your browser.

### Run Tests (Offline)

```bash
venv\Scripts\pytest.exe tests/    # Windows
# pytest tests/                    # Linux/macOS
```

### Live Agent Verification

```bash
python eval/test_agent.py --base-url http://localhost:8000
```

---

## Project Structure

```
inteli_docs_rag/
├── rag/
│   ├── config.py              # Centralised config (reads .env)
│   ├── pipeline.py            # EmbeddingManager, VectorStore, RAGRetriever
│   └── agent/                 # LangGraph Agentic RAG
│       ├── state.py           # AgentState TypedDict
│       ├── tools.py           # search_notes, calculate, list_available_notes
│       ├── prompts.py         # Prompt templates & JSON response parser
│       ├── nodes.py           # 9 execution nodes + conditional routing
│       └── graph.py           # build_agentic_rag_graph() factory
├── backend/
│   ├── server.py              # FastAPI routes (POST /chat, GET /sessions…)
│   └── chat_memory.py         # Redis session history + answer cache
├── frontend/src/              # React 18 + Vite UI
├── tests/                     # 39-test pytest suite (fully offline)
├── eval/
│   ├── test_agent.py          # Live verification CLI
│   └── eval_rag_updated.py    # LLM-judge evaluation (4 metrics)
├── rebuild_vector_store.py    # Document ingestion script
└── .env.example               # Environment variable template
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Backend status + indexed document count |
| `GET` | `/sessions` | All sessions sorted by most recent |
| `GET` | `/chat/{id}/history` | Message history for a session |
| `POST` | `/chat` | Main agentic RAG endpoint |

**`POST /chat` response payload:**
```json
{
  "question": "...",
  "answer": "...",
  "sources": [...],
  "from_cache": false,
  "agent_metadata": {
    "standalone_query": "...",
    "tool_choice": "search",
    "retrieval_retried": false,
    "guard_passed": true
  }
}
```

---

## Configuration (`.env`)

```bash
OLLAMA_BASE_URL=https://xxxx.trycloudflare.com   # Colab tunnel URL
OLLAMA_MODEL=qwen2.5:7b
AGENT_MAX_RETRIES=1          # Max CRAG + hallucination guard retries
HISTORY_WINDOW_TURNS=3       # Turns of history injected into rewriter
TOP_K=5                      # Chunks retrieved per query
SCORE_THRESHOLD=0.25         # Minimum similarity score after re-ranking
```

> **Tunnel expired?** If you see `ConnectError: getaddrinfo failed`, restart the Colab tunnel cell, copy the new URL, update `OLLAMA_BASE_URL` in `.env`, and restart uvicorn.

---

> Full architecture details, Redis schema, debugging guides, and evaluation methodology: [`docs/proj_context.md`](docs/proj_context.md)
