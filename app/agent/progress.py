"""进度上报：节点内调用 emit，LangGraph 以 stream_mode="custom" 把它推给 SSE 接口。"""
from __future__ import annotations

from langgraph.config import get_stream_writer

STEP_NAMES = {
    "rewrite_question": "改写追问",
    "extract_keywords": "抽取关键词",
    "recall_column": "召回字段",
    "recall_metric": "召回指标",
    "recall_value": "召回字段取值",
    "merge_retrieved": "合并召回结果",
    "filter_table": "筛选表和字段",
    "filter_metric": "筛选指标",
    "add_extra_context": "补充上下文",
    "generate_sql": "生成 SQL",
    "validate_sql": "校验 SQL",
    "correct_sql": "纠正 SQL",
    "run_sql": "执行 SQL",
}


def emit(step: str, status: str, detail: str | None = None) -> None:
    """status: running / success / error"""
    writer = get_stream_writer()
    writer({"type": "progress", "step": STEP_NAMES.get(step, step), "status": status, "detail": detail})
