"""LangGraph 状态图定义：在原项目 12 个节点基础上，前面加了 rewrite_question（多轮追问改写）。

rewrite_question → extract_keywords ─┬─ recall_column ─┐
                  ├─ recall_metric ─┼─ merge_retrieved ─┬─ filter_table ──┐
                  └─ recall_value ──┘                   └─ filter_metric ─┴─ add_extra_context
  → generate_sql → validate_sql ──(无错)──→ run_sql → END
                     ▲         │(有错且未超上限)
                     └─ correct_sql ◄┘      (有错且已达上限)→ END，返回错误
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from . import nodes
from .state import Context, QueryState

RECALL_NODES = ["recall_column", "recall_metric", "recall_value"]


def make_after_validate(max_retries: int):
    def after_validate(state: QueryState) -> str:
        if not state.get("error"):
            return "run_sql"
        if state.get("blocked"):
            return END  # 只读防护拦下的 SQL 不交给模型"修"，直接拒绝
        if state.get("retries", 0) < max_retries:
            return "correct_sql"
        return END  # 达到上限：不再调用模型，直接把错误返回给用户

    return after_validate


def make_faulty_generate(kind: str):
    """评测用：生成后按 kind 把第一条 SQL 改坏，纠错节点的输出不受影响。见 app/fault_injection.py。"""
    from ..fault_injection import inject

    async def generate_sql(state: QueryState, runtime: Runtime[Context]) -> dict:
        out = await nodes.generate_sql(state, runtime)
        dialect = {"mysql": "mysql", "sqlite": "sqlite"}.get(runtime.context.engine.dialect.name, "mysql")
        bad = inject(out["sql"], kind, dialect)
        if bad is None:
            return {**out, "injected_fault": None, "clean_sql": out["sql"]}
        return {"sql": bad, "injected_fault": kind, "clean_sql": out["sql"]}

    return generate_sql


def build_graph(checkpointer=None, max_retries: int = 2, sql_fault: str | None = None):
    g = StateGraph(QueryState, context_schema=Context)
    g.add_node("rewrite_question", nodes.rewrite_question)
    g.add_node("extract_keywords", nodes.extract_keywords)
    for name in RECALL_NODES:
        g.add_node(name, getattr(nodes, name))
    for name in ["merge_retrieved", "filter_table", "filter_metric", "add_extra_context",
                 "validate_sql", "correct_sql", "run_sql"]:
        g.add_node(name, getattr(nodes, name))
    g.add_node("generate_sql", make_faulty_generate(sql_fault) if sql_fault else nodes.generate_sql)

    g.add_edge(START, "rewrite_question")
    g.add_edge("rewrite_question", "extract_keywords")
    for name in RECALL_NODES:  # 扇出：三路并行
        g.add_edge("extract_keywords", name)
    g.add_edge(RECALL_NODES, "merge_retrieved")  # 扇入：三路都完成后才执行 merge
    g.add_edge("merge_retrieved", "filter_table")  # 表过滤与指标过滤互不依赖，并行
    g.add_edge("merge_retrieved", "filter_metric")
    g.add_edge(["filter_table", "filter_metric"], "add_extra_context")
    g.add_edge("add_extra_context", "generate_sql")
    g.add_edge("generate_sql", "validate_sql")
    g.add_conditional_edges("validate_sql", make_after_validate(max_retries), ["correct_sql", "run_sql", END])
    g.add_edge("correct_sql", "validate_sql")  # 校验回边：纠正后的 SQL 必须重新校验，不能直接执行
    g.add_edge("run_sql", END)
    return g.compile(checkpointer=checkpointer)
