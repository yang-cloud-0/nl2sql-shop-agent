"""LangGraph 状态图定义。"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import Context, QueryState

RECALL_NODES = ["recall_column", "recall_metric", "recall_value"]


def build_graph(checkpointer=None):
    g = StateGraph(QueryState, context_schema=Context)
    g.add_node("extract_keywords", nodes.extract_keywords)
    for name in RECALL_NODES:
        g.add_node(name, getattr(nodes, name))
    g.add_node("merge_retrieved", nodes.merge_retrieved)
    g.add_node("filter_table", nodes.filter_table)
    g.add_node("filter_metric", nodes.filter_metric)

    g.add_edge(START, "extract_keywords")
    for name in RECALL_NODES:  # 扇出：三路并行
        g.add_edge("extract_keywords", name)
    g.add_edge(RECALL_NODES, "merge_retrieved")  # 扇入：三路都完成后才执行 merge
    g.add_edge("merge_retrieved", "filter_table")  # 表过滤与指标过滤互不依赖，并行
    g.add_edge("merge_retrieved", "filter_metric")
    g.add_edge(["filter_table", "filter_metric"], END)
    return g.compile(checkpointer=checkpointer)
