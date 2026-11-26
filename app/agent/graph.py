"""LangGraph 状态图定义：12 个节点。

extract_keywords ─┬─ recall_column ─┐
                  ├─ recall_metric ─┼─ merge_retrieved ─┬─ filter_table ──┐
                  └─ recall_value ──┘                   └─ filter_metric ─┴─ add_extra_context
  → generate_sql → validate_sql ─(有错)→ correct_sql → run_sql → END
                               └(无错)───────────────→ run_sql
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import Context, QueryState

RECALL_NODES = ["recall_column", "recall_metric", "recall_value"]


def after_validate(state: QueryState) -> str:
    return "correct_sql" if state.get("error") else "run_sql"


def build_graph(checkpointer=None):
    g = StateGraph(QueryState, context_schema=Context)
    g.add_node("extract_keywords", nodes.extract_keywords)
    for name in RECALL_NODES:
        g.add_node(name, getattr(nodes, name))
    for name in ["merge_retrieved", "filter_table", "filter_metric", "add_extra_context",
                 "generate_sql", "validate_sql", "correct_sql", "run_sql"]:
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "extract_keywords")
    for name in RECALL_NODES:  # 扇出：三路并行
        g.add_edge("extract_keywords", name)
    g.add_edge(RECALL_NODES, "merge_retrieved")  # 扇入：三路都完成后才执行 merge
    g.add_edge("merge_retrieved", "filter_table")  # 表过滤与指标过滤互不依赖，并行
    g.add_edge("merge_retrieved", "filter_metric")
    g.add_edge(["filter_table", "filter_metric"], "add_extra_context")
    g.add_edge("add_extra_context", "generate_sql")
    g.add_edge("generate_sql", "validate_sql")
    g.add_conditional_edges("validate_sql", after_validate, ["correct_sql", "run_sql"])
    g.add_edge("correct_sql", "run_sql")  # 纠错只做一次，纠完直接执行
    g.add_edge("run_sql", END)
    return g.compile(checkpointer=checkpointer)
