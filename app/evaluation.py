"""评测：对每道题跑完整状态图，统计 SQL 可执行率、结果正确率、纠错触发次数、反问次数与耗时。"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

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


def same_result(a: list[list], b: list[list]) -> bool:
    """忽略行顺序与列顺序：每行转成排序后的值元组，再比较多重集合。"""
    def canon(rows):
        return sorted(tuple(sorted((_norm(v) for v in r), key=repr)) for r in rows)

    return canon(a) == canon(b)


async def run_case(graph, ctx: Context, case: dict) -> CaseResult:
    cfg = {"configurable": {"thread_id": f"eval-{uuid.uuid4().hex}"}}
    start = time.perf_counter()
    payload: object = {"question": case["question"]}
    clarified = False
    final: dict = {}
    for _ in range(2):  # 最多处理一次反问
        interrupted = None
        async for mode, chunk in graph.astream(payload, cfg, context=ctx, stream_mode=["values", "updates"]):
            if mode == "updates" and "__interrupt__" in chunk:
                interrupted = chunk["__interrupt__"][0].value
            elif mode == "values":
                final = chunk
        if not interrupted:
            break
        clarified = True
        payload = Command(resume=case.get("answer") or interrupted["options"][0])
    seconds = time.perf_counter() - start

    gold = await run_query(ctx.engine, case["gold_sql"])
    executable = not final.get("error") and "result" in final and bool(final.get("sql"))
    correct = executable and same_result(final["result"]["rows"], gold["rows"])
    return CaseResult(
        id=case["id"], question=case["question"], executable=executable, correct=correct,
        retries=final.get("retries", 0), clarified=clarified, seconds=round(seconds, 2),
        sql=final.get("sql"), error=final.get("error"),
    )


async def evaluate(ctx: Context, cases: list[dict], tag: str, max_retries: int | None = None) -> Report:
    graph = build_graph(checkpointer=InMemorySaver(), max_retries=ctx.settings.max_sql_retries if max_retries is None else max_retries)
    results = [await run_case(graph, ctx, c) for c in cases]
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
