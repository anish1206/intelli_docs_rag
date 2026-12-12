import logging
import os
from typing import Any, Dict, List, Optional

import simpleeval

logger = logging.getLogger(__name__)

_NAME_KEYS = ("filename", "file_name", "title", "source")
_BATCH_SIZE = 1000


def calculate(expression: str) -> str:
    """Safely evaluates math expressions using simpleeval.simple_eval."""
    try:
        return str(simpleeval.simple_eval(expression))
    except ZeroDivisionError:
        return "Error: Division by zero."
    except SyntaxError:
        return "Error: Invalid math expression syntax."
    except Exception as e:
        return f"Error evaluating expression: {e}"


def search_notes(retriever: Any, query: str, top_k: int = 5) -> List[Any]:
    """Calls retriever to get context. Returns [] on failure (and logs why)."""
    try:
        return retriever.retrieve(query=query, top_k=top_k) or []
    except Exception:
        logger.exception("Retrieval failed for query %r", query)
        return []


def _find_collection(retriever: Any) -> Optional[Any]:
    """Locate a Chroma-style collection on common retriever shapes."""
    candidates = (
        ("vector_store", "collection"),
        ("vector_store", "_collection"),
        ("vectorstore", "_collection"),
        ("vectorstore", "collection"),
        ("collection",),
        ("_collection",),
    )
    for path in candidates:
        obj = retriever
        try:
            for attr in path:
                obj = getattr(obj, attr)
        except Exception:
            continue
        if obj is not None and hasattr(obj, "get"):
            return obj
    return None


def _extract_name(meta: Any) -> Optional[str]:
    if not isinstance(meta, dict):
        return None
    for key in _NAME_KEYS:
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            value = value.strip()
            return os.path.basename(value.replace("\\", "/")) or value
    return None


def list_available_notes(retriever: Any) -> List[str]:
    """Return a sorted list of unique indexed document names. Always returns a list."""
    collection = _find_collection(retriever)
    if collection is None:
        logger.warning("No collection found on retriever of type %s", type(retriever).__name__)
        return []

    titles = set()
    offset = 0
    try:
        while True:
            data = collection.get(include=["metadatas"], limit=_BATCH_SIZE, offset=offset)
            metadatas = (data or {}).get("metadatas") or []
            if not metadatas:
                break
            for meta in metadatas:
                name = _extract_name(meta)
                if name:
                    titles.add(name)
            if len(metadatas) < _BATCH_SIZE:
                break
            offset += _BATCH_SIZE
    except Exception:
        logger.exception("Failed to list documents from collection")

    return sorted(titles, key=str.casefold)