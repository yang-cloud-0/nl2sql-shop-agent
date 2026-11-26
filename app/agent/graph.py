"""LangGraph 状态图定义。"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import Context, QueryState


def build_graph(checkpointer=None):
    g = StateGraph(QueryState, context_schema=Context)
    g.add_node("extract_keywords", nodes.extract_keywords)
    g.add_edge(START, "extract_keywords")
    g.add_edge("extract_keywords", END)
    return g.compile(checkpointer=checkpointer)
