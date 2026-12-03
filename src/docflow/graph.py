"""LangGraph wiring: router -> (extractor | answerer) -> validator."""
from __future__ import annotations

from pathlib import Path

from langgraph.graph import END, START, StateGraph

from .agents import State, make_answerer, make_extractor, route, validate
from .llm import LLM, get_llm
from .retrieval import Retriever

DEFAULT_POLICIES = Path(__file__).resolve().parent / "data" / "policies"


def build_graph(policies_dir: str | Path = DEFAULT_POLICIES, llm: LLM | None = None):
    llm = llm if llm is not None else get_llm()
    retriever = Retriever.from_dir(policies_dir)

    g = StateGraph(State)
    g.add_node("router", route)
    g.add_node("extract", make_extractor(llm))
    g.add_node("answer", make_answerer(retriever, llm))
    g.add_node("validate", validate)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: s["kind"], {"invoice": "extract", "question": "answer"})
    g.add_edge("extract", "validate")
    g.add_edge("answer", "validate")
    g.add_edge("validate", END)
    return g.compile()
