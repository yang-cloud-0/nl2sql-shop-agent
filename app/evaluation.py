"""评测：对每道题跑完整状态图，统计 SQL 可执行率、结果正确率、纠错触发次数、反问次数与耗时。"""
from __future__ import annotations

import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from openai import APIError

from .agent.graph import build_graph
from .agent.state import Context
from .db import run_query


@dataclass
class CaseResult:
    id: int
    question: str
    executable: bool
    correct: bool
    retries: int
    clarified: bool
    seconds: float
    sql: str | None = None
    error: str | None = None
    first_sql: str | None = None
    metric_candidates: list[str] = field(default_factory=list)
    selected_metrics: list[str] = field(default_factory=list)
    metric_blocks: list[dict[str, str]] = field(default_factory=list)
    execution_error: str | None = None
    category: str | None = None
    session: str | None = None
    turn: int | None = None
    executed_question: str | None = None
    clarification_answer: str | None = None
    returned: dict | None = None
    expected: dict | None = None
    context_trace: dict | None = None
    # 故障注入评测：fault 为本轮注入的故障类型，没注入（题目不适用或未开启）为 None
    fault: str | None = None
    clean_sql: str | None = None  # 改坏之前模型原本生成的 SQL
    clean_correct: bool | None = None  # 原 SQL 本身对不对；原本就错的题不计入修复率
    detected: bool | None = None  # 第一次校验是否报错（检出）
    blocked: bool = False  # 被只读防护当成不安全 SQL 直接拒绝


@dataclass
class Report:
    tag: str
    total: int
    executable_rate: float
    accuracy: float
    corrections_triggered: int
    clarify_count: int
    avg_seconds: float
    cases: list[CaseResult] = field(default_factory=list)

    def markdown_row(self) -> str:
        return (
            f"| {self.tag} | {self.total} | {self.executable_rate:.1%} | {self.accuracy:.1%} | "
            f"{self.corrections_triggered} | {self.clarify_count} | {self.avg_seconds:.1f}s |"
        )


def load_cases(path: str | Path = "eval/questions.yaml") -> list[dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _norm(v):
    if isinstance(v, (int, float)) or (isinstance(v, str) and _is_number(v)):
        x = float(v)
        return round(x, 4) if abs(x) < 1 else round(x, 2)
    return str(v).strip()


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def same_result(a: list[list], b: list[list], *, ordered_columns: bool = False) -> bool:
    """按行多重集合比较。独立评测可以固定列的位置。"""
    def canon(rows):
        if ordered_columns:
            return Counter(tuple(_norm(value) for value in row) for row in rows)
        return sorted(tuple(sorted((_norm(value) for value in row), key=repr)) for row in rows)

    return canon(a) == canon(b)


def _trace_tables(tables):
    return {table["name"]: {col["name"]: col["values"] for col in table["columns"]} for table in tables}


async def run_case(graph, ctx: Context, case: dict, *, thread_id: str | None = None,
                   ordered_columns: bool = False, trace_context: bool = False) -> CaseResult:
    cfg = {"configurable": {"thread_id": thread_id or f"eval-{uuid.uuid4().hex}"}}
    start = time.perf_counter()
    payload: object = {"question": case["question"]}
    clarified = False
    final: dict = {}
    first_sql = None
    latest_sql = ""
    returned = None
    executed_question = case["question"]
    clarification_answer = None
    metric_candidates = []
    selected_metrics = []
    metric_blocks = []
    context_trace = {} if trace_context else None
    fault = clean_sql = detected = None
    for attempt in range(2):  # 最多处理一次反问
        interrupted = None
        async for mode, chunk in graph.astream(payload, cfg, context=ctx, stream_mode=["values", "updates"]):
            if mode == "updates":
                if "__interrupt__" in chunk:
                    interrupted = chunk["__interrupt__"][0].value
                if "rewrite_question" in chunk:
                    executed_question = chunk["rewrite_question"].get("question", executed_question)
                if "run_sql" in chunk:
                    returned = chunk["run_sql"].get("result")
                if "merge_retrieved" in chunk:
                    metric_candidates = [m["name"] for m in chunk["merge_retrieved"]["metric_infos"]]
                if context_trace is not None:
                    if "recall_value" in chunk:
                        context_trace["value_hits"] = chunk["recall_value"]["value_hits"]
                        context_trace["product_scope"] = chunk["recall_value"].get("product_scope", {})
                    if "merge_retrieved" in chunk:
                        context_trace["merged_tables"] = _trace_tables(chunk["merge_retrieved"]["table_infos"])
                    if "filter_table" in chunk:
                        context_trace["selected_tables"] = _trace_tables(chunk["filter_table"]["table_infos"])
                if "filter_metric" in chunk:
                    selected_metrics = [m["name"] for m in chunk["filter_metric"]["metric_infos"]]
                if "generate_sql" in chunk:
                    latest_sql = first_sql = chunk["generate_sql"]["sql"]
                    fault = chunk["generate_sql"].get("injected_fault")
                    clean_sql = chunk["generate_sql"].get("clean_sql")
                    detected = None
                if "correct_sql" in chunk:
                    latest_sql = chunk["correct_sql"]["sql"]
                validation = chunk.get("validate_sql") or {}
                if "validate_sql" in chunk and detected is None:
                    detected = bool(validation.get("error"))
                if validation.get("metric_issue"):
                    metric_blocks.append({"sql": latest_sql, "reason": validation["error"]})
            elif mode == "values":
                final = chunk
        if not interrupted:
            break
        clarified = True
        if attempt == 0:
            clarification_answer = case.get("answer") or interrupted["options"][0]
            payload = Command(resume=clarification_answer)
    seconds = time.perf_counter() - start

    gold = await run_query(ctx.engine, case["gold_sql"])
    error = "口径反问未完成" if interrupted else final.get("error")
    # 同一会话的状态里可能仍有上一轮的 SQL 和结果，只计本轮 run_sql 的输出。
    executable = bool(not error and returned is not None and "rows" in returned and first_sql)
    correct = executable and same_result(returned["rows"], gold["rows"], ordered_columns=ordered_columns)
    clean_correct = None
    if fault and clean_sql:
        try:
            clean_rows = (await run_query(ctx.engine, clean_sql))["rows"]
            clean_correct = same_result(clean_rows, gold["rows"], ordered_columns=ordered_columns)
        except Exception:
            clean_correct = False
    return CaseResult(
        id=case["id"], question=case["question"], executable=executable, correct=correct,
        retries=final.get("retries", 0), clarified=clarified, seconds=round(seconds, 2),
        sql=final.get("sql") if first_sql else None, error=error, first_sql=first_sql,
        metric_candidates=metric_candidates, selected_metrics=selected_metrics, metric_blocks=metric_blocks,
        executed_question=executed_question, clarification_answer=clarification_answer, returned=returned, expected=gold,
        context_trace=context_trace,
        fault=fault, clean_sql=clean_sql if fault else None, clean_correct=clean_correct,
        detected=detected if fault else None, blocked=bool(final.get("blocked")) if fault else False,
    )


async def evaluate(
    ctx: Context, cases: list[dict], tag: str, max_retries: int | None = None,
    on_case: Callable[[CaseResult], None] | None = None,
    *, ordered_columns: bool = False, trace_context: bool = False, sql_fault: str | None = None,
) -> Report:
    graph = build_graph(checkpointer=InMemorySaver(),
                        max_retries=ctx.settings.max_sql_retries if max_retries is None else max_retries,
                        sql_fault=sql_fault)
    results = []
    run_id = uuid.uuid4().hex
    turns: dict[str, int] = {}
    for index, case in enumerate(cases):
        session = case.get("session")
        thread_id = f"eval-{run_id}-session-{session}" if session else f"eval-{run_id}-case-{index}"
        started = time.perf_counter()
        try:
            result = await run_case(graph, ctx, case, thread_id=thread_id, ordered_columns=ordered_columns,
                                    trace_context=trace_context)
        except (APIError, TimeoutError) as exc:
            result = CaseResult(
                id=case["id"], question=case["question"], executable=False,
                correct=False, retries=0, clarified=False,
                seconds=round(time.perf_counter() - started, 2), execution_error=type(exc).__name__,
            )
        result.category = case.get("category")
        result.session = session
        if session:
            turns[session] = turns.get(session, 0) + 1
            result.turn = turns[session]
        results.append(result)
        if on_case:
            on_case(result)
    n = len(results) or 1
    return Report(
        tag=tag,
        total=len(results),
        executable_rate=sum(r.executable for r in results) / n,
        accuracy=sum(r.correct for r in results) / n,
        corrections_triggered=sum(1 for r in results if r.retries > 0),
        clarify_count=sum(r.clarified for r in results),
        avg_seconds=sum(r.seconds for r in results) / n,
        cases=results,
    )


def report_to_dict(report: Report) -> dict:
    return asdict(report)


def fault_summary(cases: list[CaseResult]) -> dict:
    """故障注入的汇总口径：
    - 适用：这道题的 SQL 能注入这类故障；
    - 有效样本：适用，且改坏前的原 SQL 结果正确（原本就错的题，修没修好说明不了纠错能力）；
    - 检出率：有效样本里第一次校验就报错的比例；
    - 修复率：有效样本里最终结果正确的比例；
    - 无纠错回边时的正确率：同一批样本里“没检出且结果仍正确”的比例。没有回边时检出即失败，
      没检出则执行同一条 SQL，所以可以从本次运行精确推出，不必再跑一遍。
    """
    applied = [c for c in cases if c.fault]
    valid = [c for c in applied if c.clean_correct]
    n = len(valid) or 1
    return {
        "applicable": len(applied),
        "valid": len(valid),
        "detected": sum(bool(c.detected) for c in valid),
        "recovered": sum(c.correct for c in valid),
        "blocked": sum(c.blocked for c in valid),
        "silent_wrong": sum(not c.detected and not c.correct for c in valid),
        "correct_without_retry": sum(not c.detected and c.correct for c in valid),
        "detect_rate": sum(bool(c.detected) for c in valid) / n,
        "recover_rate": sum(c.correct for c in valid) / n,
        "no_retry_rate": sum(not c.detected and c.correct for c in valid) / n,
        "avg_retries_recovered": (sum(c.retries for c in valid if c.correct) / max(1, sum(c.correct for c in valid))),
    }
