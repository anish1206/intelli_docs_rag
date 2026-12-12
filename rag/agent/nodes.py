from typing import Callable, Any
from .state import AgentState
from .tools import calculate, search_notes, list_available_notes
from .prompts import (
    REWRITE_PROMPT,
    ROUTER_PROMPT,
    CRAG_GRADER_PROMPT,
    REFORMULATE_PROMPT,
    GENERATE_PROMPT,
    GUARD_PROMPT,
    DIRECT_PROMPT,
    EXTRACT_MATH_PROMPT,
    clean_json_response
)
import logging
import re

from rag.config import AGENT_MAX_RETRIES

logger = logging.getLogger(__name__)

VALID_TOOLS = {"search", "calculate", "list_docs", "direct"}
_LIST_DOCS_HINT = re.compile(
    r"\b(what|which|list|show)\b.*\b(documents?|docs?|files?|notes?|pdfs?)\b", re.IGNORECASE
)


def _join_doc_texts(docs: list) -> str:
    texts = []
    for doc in docs:
        if hasattr(doc, "page_content"):
            texts.append(doc.page_content)
        elif isinstance(doc, dict):
            texts.append(doc.get("content") or doc.get("page_content") or str(doc))
        else:
            texts.append(str(doc))
    return "\n\n".join(texts)


def create_rewriter_node(llm: Any) -> Callable[[AgentState], dict]:
    def rewrite_query_node(state: AgentState) -> dict:
        if not state.get("history"):
            return {"standalone_query": state["question"]}

        prompt = REWRITE_PROMPT.format(
            history=state["history"],
            question=state["question"]
        )
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)
        return {"standalone_query": content.strip()}

    return rewrite_query_node


def create_router_node(llm: Any) -> Callable[[AgentState], dict]:
    def router_node(state: AgentState) -> dict:
        query = state["standalone_query"]
        tool = None
        try:
            prompt = ROUTER_PROMPT.format(question=query)
            response = llm.invoke(prompt)
            content = response.content if hasattr(response, 'content') else str(response)
            tool = clean_json_response(content).get("tool")
        except Exception:
            logger.exception("Router LLM call failed")

        if tool not in VALID_TOOLS:
            # Unparseable/invalid output: don't silently fall to "direct".
            tool = "list_docs" if _LIST_DOCS_HINT.search(query) else "search"
            logger.warning("Router output invalid; falling back to %r", tool)
        return {"tool_choice": tool}

    return router_node


def create_search_node(retriever: Any) -> Callable[[AgentState], dict]:
    def search_node(state: AgentState) -> dict:
        query = state["standalone_query"]
        docs = search_notes(retriever, query)

        # Format sources
        sources = []
        for doc in docs:
            # Depending on how retriever returns documents, extract metadata
            meta = doc.metadata if hasattr(doc, 'metadata') else doc.get('metadata', {})
            if meta:
                sources.append(meta)

        return {"documents": docs, "sources": sources}

    return search_node


def create_calculate_node(llm: Any) -> Callable[[AgentState], dict]:
    def calculate_node(state: AgentState) -> dict:
        query = state["standalone_query"]
        expression = query
        result = calculate(expression)

        if result.startswith("Error"):
            try:
                response = llm.invoke(EXTRACT_MATH_PROMPT.format(question=query))
                content = response.content if hasattr(response, 'content') else str(response)
                content = content.strip().strip("`")
                if content and content.upper() != "NONE":
                    expression = content
                    result = calculate(expression)
            except Exception:
                logger.exception("Math extraction failed; evaluating raw query")

        if result.startswith("Error"):
            answer = f"I couldn't evaluate that. {result}"
        else:
            answer = f"{expression} = {result}"
        return {"tool_output": result, "final_answer": answer}

    return calculate_node


def create_direct_node(llm: Any) -> Callable[[AgentState], dict]:
    def direct_node(state: AgentState) -> dict:
        response = llm.invoke(DIRECT_PROMPT.format(question=state["standalone_query"]))
        content = response.content if hasattr(response, 'content') else str(response)
        return {"final_answer": content.strip(), "documents": [], "sources": []}

    return direct_node


def create_list_docs_node(retriever: Any) -> Callable[[AgentState], dict]:
    def list_docs_node(state: AgentState) -> dict:
        docs = list_available_notes(retriever)
        if not docs:
            answer = "There are currently no documents indexed."
        else:
            answer = "Here are the available documents:\n" + "\n".join(f"- {d}" for d in docs)
        return {"tool_output": docs, "final_answer": answer}

    return list_docs_node


def create_grade_node(llm: Any) -> Callable[[AgentState], dict]:
    def grade_documents_node(state: AgentState) -> dict:
        docs = state.get("documents", [])
        if not docs:
            return {"is_relevant": False}

        # Combine doc texts for grading
        combined_docs = _join_doc_texts(docs)

        prompt = CRAG_GRADER_PROMPT.format(
            document=combined_docs,
            question=state["standalone_query"]
        )
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)
        parsed = clean_json_response(content)

        return {"is_relevant": parsed.get("relevant", False)}

    return grade_documents_node


def create_reformulate_node(llm: Any) -> Callable[[AgentState], dict]:
    def reformulate_query_node(state: AgentState) -> dict:
        prompt = REFORMULATE_PROMPT.format(question=state["standalone_query"])
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)

        retries = state.get("retrieval_retry_count", 0)
        return {
            "standalone_query": content.strip(),
            "retrieval_retry_count": retries + 1
        }

    return reformulate_query_node


def create_generator_node(llm: Any, retriever: Any) -> Callable[[AgentState], dict]:
    def generate_answer_node(state: AgentState) -> dict:
        # Format context
        docs = state.get("documents", [])

        if hasattr(retriever, 'format_context_for_llm'):
            context = retriever.format_context_for_llm(docs)
        else:
            context = _join_doc_texts(docs)

        tool_out = state.get("tool_output")
        if tool_out:
            context += f"\n\nTool Output:\n{tool_out}"

        prompt = GENERATE_PROMPT.format(
            context=context,
            question=state["standalone_query"]
        )
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)
        return {"final_answer": content.strip()}

    return generate_answer_node


def create_guard_node(llm: Any) -> Callable[[AgentState], dict]:
    def hallucination_guard_node(state: AgentState) -> dict:
        context = _join_doc_texts(state.get("documents", []))

        prompt = GUARD_PROMPT.format(
            context=context,
            answer=state["final_answer"]
        )
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, 'content') else str(response)
        parsed = clean_json_response(content)

        is_grounded = parsed.get("grounded", False)
        retries = state.get("hallucination_retry_count", 0)

        if not is_grounded and retries < AGENT_MAX_RETRIES:
            return {
                "is_grounded": False,
                "hallucination_retry_count": retries + 1
            }

        return {"is_grounded": True}

    return hallucination_guard_node


# Conditional routing helpers
def route_decision(state: AgentState) -> str:
    choice = state.get("tool_choice")
    if choice in ["search", "calculate", "list_docs"]:
        return choice
    return "direct"


def crag_decision(state: AgentState) -> str:
    if state.get("is_relevant"):
        return "proceed"
    if state.get("retrieval_retry_count", 0) >= AGENT_MAX_RETRIES:
        return "proceed"
    return "retry"


def guard_decision(state: AgentState) -> str:
    if state.get("is_grounded"):
        return "pass"
    if state.get("hallucination_retry_count", 0) >= AGENT_MAX_RETRIES:
        return "pass"
    return "regenerate"