"""故障注入的离线检出率：python -m scripts.fault_offline --tag fault-offline-v2

不调用模型。把原 40 题的标准 SQL 当作“模型原本写对的 SQL”，按五类故障改坏，
直接调用 validate_sql 节点，看校验能不能在执行前发现问题：
- 检出：validate_sql 返回 error（会走纠错回边，或被只读防护直接拒绝）；
- 拦截：被只读防护当成不安全 SQL 拒绝，不会进入纠错；
- 漏检后答错：没检出，执行出来的结果和标准答案不一致，用户会直接看到错的数。
指标口径用真实模型那次全量评测（eval/records/2026-12-02-product-scope/after-original-40.json）
里 filter_metric 实际选中的指标，和线上校验时拿到的上下文一致。
真实模型的修复率要用 python -m scripts.eval --fault all 跑。
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import yaml
from sqlalchemy import text

import app.agent.nodes as nodes
from app.agent.product_scope import recall_product_scope
from app.agent.state import Context
from app.agent.value_check import missing_status_filter, unknown_values
from app.build import build_knowledge
from app.config import Settings
from app.db import make_engine, run_query
from app.embedding import HashEmbedder, register_vocabulary
from app.evaluation import same_result
from app.fault_injection import KINDS, inject
from app.meta import MetaRepository
from app.sample_db import DDL, generate, insert_statements
from app.stores import InMemoryValueSearch, MetaVectorStore

RECORD = "eval/records/2026-12-02-product-scope/after-original-40.json"


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--baseline-validators", action="store_true",
                        help="关闭本次新增的取值校验，并把未知表名按旧规则直接拒绝，用来复现修复前的数据")
    args = parser.parse_args()
    nodes.emit = lambda *a, **k: None  # 不在图里运行，没有进度通道

    from qdrant_client import AsyncQdrantClient

    engine = make_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        for stmt in DDL + insert_statements(generate()):
            await conn.execute(text(stmt))
    repo = MetaRepository.from_yaml("meta/meta.yaml")
    register_vocabulary(repo.vocabulary())
    values = InMemoryValueSearch()
    vstore = MetaVectorStore(AsyncQdrantClient(location=":memory:"), HashEmbedder(64))
    await build_knowledge(repo, vstore, values, engine)
    settings = Settings(_env_file=None)
    if args.baseline_validators:
        settings.check_values = False
        settings.correct_unknown_tables = False
    ctx = Context(repo=repo, vstore=vstore, values=values, engine=engine, llm=None, settings=settings)
    runtime = SimpleNamespace(context=ctx)

    selected = {c["id"]: c["selected_metrics"] for c in json.loads(Path(RECORD).read_text(encoding="utf-8"))["cases"]}
    cases = yaml.safe_load(Path("eval/questions.yaml").read_text(encoding="utf-8"))
    rows, summary = [], {}
    for kind in KINDS:
        s = {"applicable": 0, "detected": 0, "blocked": 0, "silent_wrong": 0, "silent_same": 0}
        for case in cases:
            bad = inject(case["gold_sql"], kind, "sqlite")
            if bad is None:
                continue
            s["applicable"] += 1
            metric_infos = [
                {"name": m.name, "description": m.description, "expression": m.expression, "condition": m.condition}
                for m in (repo.metrics[n] for n in selected.get(case["id"], []))
            ]
            state = {
                "question": case["question"], "sql": bad, "retries": 0, "metric_infos": metric_infos,
                "product_scope": await recall_product_scope(case["question"], values),
            }
            out = await nodes.validate_sql(state, runtime)
            row = {"kind": kind, "id": case["id"], "sql": bad, "error": out.get("error"), "blocked": bool(out.get("blocked"))}
            if out.get("error"):
                s["detected"] += 1
                s["blocked"] += row["blocked"]
            else:
                gold = (await run_query(engine, case["gold_sql"]))["rows"]
                try:
                    got = (await run_query(engine, out["sql"]))["rows"]
                    same = same_result(got, gold)
                except Exception as exc:  # 校验没拦住、执行才报错
                    same, row["run_error"] = False, str(exc).splitlines()[0]
                row["result_same"] = same
                s["silent_same" if same else "silent_wrong"] += 1
            rows.append(row)
        summary[kind] = s
    # 误报：真实模型答对过的 SQL 重新过一遍新增的取值和状态校验，不应该被打回去
    false_alarms, replayed, seen = [], 0, set()
    for f in sorted(Path("eval/records").glob("**/*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        for c in (data.get("cases", []) if isinstance(data, dict) else []):
            if not c.get("correct") or not c.get("sql") or not (c.get("executed_question") or c.get("question")):
                continue
            question = c.get("executed_question") or c["question"]
            key = (question, c["sql"])
            if key in seen:
                continue
            seen.add(key)
            replayed += 1
            # 只重放本次新增的取值 / 状态校验；旧校验依赖运行时改过的口径上下文，记录里没有完整保存
            problems = await unknown_values(c["sql"], "sqlite", repo, values, question)
            if status_issue := missing_status_filter(c["sql"], question, "sqlite"):
                problems.append(status_issue)
            if problems:
                false_alarms.append({"file": f.as_posix(), "id": c["id"], "question": question,
                                     "sql": c["sql"], "error": "；".join(problems)})
    await engine.dispose()

    out = Path("eval/results") / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "replayed_correct": replayed,
                                          "false_alarms": false_alarms, "cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("| 故障 | 适用题数 | 检出 | 其中被当成不安全拦截（不进纠错） | 漏检后答错 | 漏检但结果碰巧一致 |")
    print("|---|---|---|---|---|---|")
    for kind, s in summary.items():
        print(f"| {kind} | {s['applicable']} | {s['detected']} | {s['blocked']} | {s['silent_wrong']} | {s['silent_same']} |")
    print(f"\n新增校验误报：真实模型答对过的 {replayed} 条 SQL 重放，被打回 {len(false_alarms)} 条")
    for fa in false_alarms:
        print(f"  {fa['file']}#{fa['id']} {fa['question']} | {fa['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
