"""Phase 13: Bounded, stateful LangGraph Agentic AI Tutor (optional post-core workflow)."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.images import select_image
from app.llm import generate_answer
from app.rag import REFUSAL_MESSAGE, SYSTEM_PROMPT, retrieve_top_k
from app.store import load_topic


class TutorAgentState(TypedDict):
    topic_id: str
    question: str
    rewritten_query: str
    intent: str
    retries: int
    max_retries: int
    retrieved: list[dict[str, Any]]
    top_score: float
    answer: str
    refused: bool
    image: dict[str, Any] | None


def _classify_and_rewrite(state: TutorAgentState) -> dict[str, Any]:
    q = state["question"].strip()
    intent = "quiz" if "quiz" in q.lower() else "explain"
    return {"intent": intent, "rewritten_query": q}


def _retrieve_node(state: TutorAgentState) -> dict[str, Any]:
    chunks, vectors, _ = load_topic(state["topic_id"])
    retrieved, top_score = retrieve_top_k(state["rewritten_query"], chunks, vectors)
    return {"retrieved": retrieved, "top_score": top_score}


def _route_after_retrieve(state: TutorAgentState) -> str:
    if state["retrieved"]:
        return "generate"
    if state["retries"] < state["max_retries"]:
        return "retry"
    return "refuse"


def _retry_node(state: TutorAgentState) -> dict[str, Any]:
    return {"retries": state["retries"] + 1}


def _refuse_node(_state: TutorAgentState) -> dict[str, Any]:
    return {"answer": REFUSAL_MESSAGE, "refused": True, "image": None}


def _generate_node(state: TutorAgentState) -> dict[str, Any]:
    ctx = "\n\n".join(f"[{c['id']} | Pages {c['pages']}] {c['text']}" for c in state["retrieved"])
    prompt = f"CONTEXT:\n{ctx}\n\nQUESTION:\n{state['question']}"
    ans = generate_answer(SYSTEM_PROMPT, prompt)
    refused = "couldn't find that in this chapter" in ans.lower()
    img = select_image(state["question"], ans, state["topic_id"], refused=refused)
    return {"answer": ans, "refused": refused, "image": img}


def build_tutor_graph():
    """Compile and return the bounded LangGraph tutor workflow."""
    graph = StateGraph(TutorAgentState)
    graph.add_node("classify", _classify_and_rewrite)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("retry", _retry_node)
    graph.add_node("refuse", _refuse_node)
    graph.add_node("generate", _generate_node)

    graph.set_entry_point("classify")
    graph.add_edge("classify", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        _route_after_retrieve,
        {"generate": "generate", "retry": "retry", "refuse": "refuse"},
    )
    graph.add_edge("retry", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)
    return graph.compile()
