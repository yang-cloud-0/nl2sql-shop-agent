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

from app.evaluation import evaluate, load_cases, report_to_dict
from app.main import default_context


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--max-retries", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题，调试用")
    parser.add_argument("--local", action="store_true", help="不连 Docker 依赖，用本地内存实现")
    parser.add_argument("--no-metric-check", action="store_true", help="关闭指标口径检查，做对照实验")
    args = parser.parse_args()

    if args.local:
        from app.local_context import local_context

        ctx = await local_context()
    else:
        ctx = await default_context()
    if args.no_metric_check:
        ctx.settings.check_metric_conditions = False
    cases = load_cases()[: args.limit]
    report = await evaluate(ctx, cases, args.tag, args.max_retries)
    out = Path("eval/results") / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report_to_dict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print("| 版本 | 题数 | SQL 可执行率 | 结果正确率 | 触发纠错 | 反问 | 平均耗时 |")
    print("|---|---|---|---|---|---|---|")
    print(report.markdown_row())
    for c in report.cases:
        if not c.correct:
            print(f"  ✗ #{c.id} {c.question}  error={c.error}  sql={c.sql}")
    await ctx.engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
