"""LangGraph orchestration.

    START -> collector --(valid?)--> detector --(flaky tests?)--> failure_analyzer -> recommendation -> report -> END
                 |                       |
                 +-- invalid --> invalid_input -> END
                                         +-- none --------------------------------------------> report -> END
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from agents.collector import collector_node
from agents.detector import detector_node
from agents.failure_analyzer import failure_analyzer_node
from agents.recommendation import recommendation_node
from agents.report_generator import invalid_input_node, report_node
from graph.state import FlakyState


def route_after_collector(state: FlakyState) -> str:
    return "detector" if state.get("is_valid") else "invalid_input"


def route_after_detector(state: FlakyState) -> str:
    """Skip the (potentially LLM-backed) analysis stages when nothing is flaky."""
    return "failure_analyzer" if state.get("flaky_tests") else "report"


def build_graph() -> StateGraph:
    g = StateGraph(FlakyState)
    g.add_node("collector", collector_node)
    g.add_node("detector", detector_node)
    g.add_node("failure_analyzer", failure_analyzer_node)
    g.add_node("recommendation", recommendation_node)
    g.add_node("report", report_node)
    g.add_node("invalid_input", invalid_input_node)

    g.add_edge(START, "collector")
    g.add_conditional_edges("collector", route_after_collector,
                            {"detector": "detector", "invalid_input": "invalid_input"})
    g.add_conditional_edges("detector", route_after_detector,
                            {"failure_analyzer": "failure_analyzer", "report": "report"})
    g.add_edge("failure_analyzer", "recommendation")
    g.add_edge("recommendation", "report")
    g.add_edge("report", END)
    g.add_edge("invalid_input", END)
    return g


@lru_cache(maxsize=1)
def get_app():
    return build_graph().compile()


def run_workflow(**inputs) -> FlakyState:
    """Run the compiled graph. Accepts any key of :class:`FlakyState` (e.g. ``raw_content``, ``filename``)."""
    inputs.setdefault("warnings", [])
    inputs.setdefault("trace", [])
    return get_app().invoke(inputs)
