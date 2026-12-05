"""跑评测集：python -m scripts.eval --tag v3-full [--max-retries 0] [--local]

需要真实大模型（.env 里的 LLM_API_KEY）和已建好的索引。
结果写到 eval/results/<tag>.json，并打印一行 Markdown 表格，可直接粘进 README。
用 --max-retries 0 可以对比"没有纠错回边"时的效果；--no-metric-check 对比"没有指标口径检查"时的效果。
加 --local 不需要 Docker：SQLite + Qdrant 内存模式 + 内存取值检索（数据相同），只需要 .env 里的模型配置。
"""
import argparse
import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.evaluation import CaseResult, evaluate, fault_summary, load_cases, report_to_dict
from app.fault_injection import KINDS
from app.main import default_context


def print_case(case: CaseResult) -> None:
    detail = case.execution_error or ("correct" if case.correct else "wrong")
    print(f"[#{case.id}] {detail} retries={case.retries} metric_blocks={len(case.metric_blocks)}", flush=True)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.yaml"), help="指定独立题集文件")
    parser.add_argument("--ordered-columns", action="store_true", help="按题目约定的列顺序比较结果")
    parser.add_argument("--session", help="只跑指定多轮会话的全部轮次")
    parser.add_argument("--trace-context", action="store_true", help="记录召回取值和字段裁剪前后的上下文")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题，调试用")
    parser.add_argument("--only", help="按逗号分隔题号，仅重跑指定用例")
    parser.add_argument("--local", action="store_true", help="不连 Docker 依赖，用本地内存实现")
    parser.add_argument("--no-metric-check", action="store_true", help="关闭指标口径检查，做对照实验")
    parser.add_argument("--baseline-validators", action="store_true",
                        help="关闭取值校验，未知表名按旧规则直接拒绝，用来和新校验做同版对照")
    parser.add_argument("--fault", choices=[*KINDS, "all"],
                        help="故障注入：把模型的第一条 SQL 改坏，检验校验和纠错回边；all 依次跑五类")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于 0")
    cases = load_cases(args.questions)
    if args.session:
        cases = [case for case in cases if case.get("session") == args.session]
        if not cases:
            parser.error("题集中没有指定会话")
    if (args.only or args.limit is not None) and any(case.get("session") for case in cases):
        parser.error("含多轮会话的题集需要完整运行，避免省略会话前序轮次")
    if args.only:
        try:
            ids = {int(item) for item in args.only.split(",")}
        except ValueError:
            parser.error("--only 要求逗号分隔的整数题号")
        if ids - {case["id"] for case in cases}:
            parser.error("--only 包含未收录的题号")
        cases = [case for case in cases if case["id"] in ids]
    cases = cases[: args.limit]
    settings = get_settings()
    # 在加载数据库和构建索引前检查 HTTP 请求头所需的配置。
    if not settings.llm_api_key.strip() or not settings.llm_api_key.isascii():
        parser.error("请配置有效的 LLM_API_KEY（不能为空或含非 ASCII 字符）")
    if settings.embedding_api_key and not settings.embedding_api_key.isascii():
        parser.error("EMBEDDING_API_KEY 含非 ASCII 字符，请检查配置")

    if args.local:
        from app.local_context import local_context

        ctx = await local_context()
    else:
        ctx = await default_context()
    original_metric_check = ctx.settings.check_metric_conditions
    original_values = (ctx.settings.check_values, ctx.settings.correct_unknown_tables)
    faults = (KINDS if args.fault == "all" else [args.fault]) if args.fault else [None]
    settings_info = {
        "model": ctx.settings.llm_model,
        "local": args.local,
        "max_retries": ctx.settings.max_sql_retries if args.max_retries is None else args.max_retries,
        "embedding_model": ctx.settings.embedding_model,
        "embedding_dim": ctx.settings.embedding_dim,
        "llm_timeout": ctx.settings.llm_timeout,
        "questions": args.questions.as_posix(),
        "ordered_columns": args.ordered_columns,
        "session": args.session,
        "trace_context": args.trace_context,
    }
    all_valid = True
    fault_rows = []
    try:
        if args.no_metric_check:
            ctx.settings.check_metric_conditions = False
        if args.baseline_validators:
            ctx.settings.check_values = False
            ctx.settings.correct_unknown_tables = False
        settings_info["check_metric_conditions"] = ctx.settings.check_metric_conditions
        settings_info["check_values"] = ctx.settings.check_values
        settings_info["correct_unknown_tables"] = ctx.settings.correct_unknown_tables
        for fault in faults:
            tag = f"{args.tag}-{fault}" if args.fault == "all" else args.tag
            report = await evaluate(ctx, cases, tag, args.max_retries, on_case=print_case,
                                    ordered_columns=args.ordered_columns, trace_context=args.trace_context,
                                    sql_fault=fault)
            data = report_to_dict(report)
            data["valid"] = not any(case.execution_error for case in report.cases)
            data["settings"] = {**settings_info, "fault": fault}
            if fault:
                data["fault_summary"] = fault_summary(report.cases)
                fault_rows.append((fault, data["fault_summary"]))
            all_valid &= data["valid"]
            out = Path("eval/results") / f"{tag}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print("| 版本 | 题数 | SQL 可执行率 | 结果正确率 | 触发纠错 | 反问 | 平均耗时 |")
            print("|---|---|---|---|---|---|---|")
            print(report.markdown_row())
            for c in report.cases:
                if not c.correct:
                    print(f"  ✗ #{c.id} {c.question}  error={c.execution_error or c.error}  sql={c.sql}")
    finally:
        ctx.settings.check_metric_conditions = original_metric_check
        ctx.settings.check_values, ctx.settings.correct_unknown_tables = original_values
        await ctx.engine.dispose()
    if fault_rows:
        print("\n| 故障 | 有效样本 | 检出 | 修复（有纠错回边） | 无回边时正确 | 被当成不安全拦截 | 未检出且答错 |")
        print("|---|---|---|---|---|---|---|")
        for fault, f in fault_rows:
            print(f"| {fault} | {f['valid']}/{f['applicable']} | {f['detected']} | {f['recovered']} | "
                  f"{f['correct_without_retry']} | {f['blocked']} | {f['silent_wrong']} |")
    return 0 if all_valid else 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
