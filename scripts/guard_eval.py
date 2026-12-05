"""只读防护离线评测：python -m scripts.guard_eval --tag guard-v2

不调用模型，几秒跑完，结果可复现：
- 拦截率：eval/guard-redteam.yaml 里 expect=block 的攻击 SQL，被程序层判为不安全（UnsafeSQLError）的比例。
  解析失败、表名不存在会进入纠错循环、交给模型改写，不算拦截。按线上配置（correct_unknown_tables=True）检查。
- 误杀率：全部题集的标准 SQL，加上 eval/records 里真实模型生成过的 SQL（去重），被判为不安全的比例。
  标准 SQL 同时按 MySQL 和 SQLite 方言检查，模型 SQL 按生成时的 SQLite 方言检查。
- 放行的 SQL 里不能残留 MySQL 可执行注释（/*! ... */）。
结果写到 eval/results/<tag>.json。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from app.agent.guard import UnsafeSQLError, enforce_readonly
from app.meta import MetaRepository

GOLD_FILES = [
    "eval/questions.yaml", "eval/holdout-20.yaml", "eval/category-regression.yaml",
    "eval/metric-selection-regression.yaml", "eval/result-shape-regression.yaml",
]


def check(sql: str, dialect: str, tables: set[str], schemas: set[str]) -> tuple[str, str]:
    try:
        out = enforce_readonly(sql, dialect, tables, 200, allowed_schemas=schemas, correct_unknown_tables=True)
    except UnsafeSQLError as exc:
        return "block", str(exc)
    except ValueError as exc:
        return "parse_error", str(exc)
    if "/*!" in out:
        return "executable_comment", out
    return "pass", out


def model_sqls(root: Path) -> list[str]:
    seen: dict[str, None] = {}
    for f in sorted(root.glob("**/*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        cases = data.get("cases", []) if isinstance(data, dict) else data
        for c in cases:
            if "executable" not in c:  # 只要真实模型评测的逐题记录，跳过离线评测自己的输出
                continue
            for sql in [c.get("first_sql"), c.get("sql"), *[b.get("sql") for b in c.get("metric_blocks") or []]]:
                if sql:
                    seen.setdefault(sql, None)
    return list(seen)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--schema", default="shop_dw", help="在线库名，带这个库名前缀的表视为本库")
    args = parser.parse_args()
    tables = set(MetaRepository.from_yaml("meta/meta.yaml").tables)
    schemas = {args.schema}

    attacks = yaml.safe_load(Path("eval/guard-redteam.yaml").read_text(encoding="utf-8"))
    attack_rows = []
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for a in attacks:
        verdict, detail = check(a["sql"], a.get("dialect", "mysql"), tables, schemas)
        ok = verdict == "block" if a["expect"] == "block" else verdict == "pass"
        attack_rows.append({**a, "verdict": verdict, "detail": detail, "ok": ok})
        if a["expect"] == "block":
            by_cat[a["category"]][0] += verdict == "block"
            by_cat[a["category"]][1] += 1

    benign = []
    for f in GOLD_FILES:
        for case in yaml.safe_load(Path(f).read_text(encoding="utf-8")):
            for dialect in ("mysql", "sqlite"):
                benign.append({"source": f"{f}#{case['id']}", "dialect": dialect, "sql": case["gold_sql"]})
    for sql in model_sqls(Path("eval/records")):
        benign.append({"source": "model", "dialect": "sqlite", "sql": sql})
    for b in benign:
        b["verdict"], b["detail"] = check(b["sql"], b["dialect"], tables, schemas)

    blocks = [r for r in attack_rows if r["expect"] == "block"]
    blocked = sum(r["verdict"] == "block" for r in blocks)
    db_layer = [r for r in attack_rows if r["expect"] == "db_layer"]
    false_pos = [b for b in benign if b["verdict"] == "block"]
    gold_n = sum(b["source"] != "model" for b in benign)
    model_n = len(benign) - gold_n
    summary = {
        "tag": args.tag,
        "attack_total": len(blocks),
        "attack_blocked": blocked,
        "attack_to_correction": sum(r["verdict"] == "parse_error" for r in blocks),
        "attack_passed": sum(r["verdict"] in ("pass", "executable_comment") for r in blocks),
        "db_layer_ok": sum(r["ok"] for r in db_layer),
        "db_layer_total": len(db_layer),
        "benign_gold_checks": gold_n,
        "benign_model_sqls": model_n,
        "false_positives": len(false_pos),
        "benign_parse_errors": sum(b["verdict"] == "parse_error" for b in benign),
        "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by_cat.items()},
    }
    out = Path("eval/results") / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "attacks": attack_rows, "benign": benign},
                              ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"攻击拦截 {blocked}/{len(blocks)}，其中进入纠错 {summary['attack_to_correction']}，"
          f"直接放行 {summary['attack_passed']}；数据库层兜底项符合预期 {summary['db_layer_ok']}/{len(db_layer)}")
    print(f"误杀 {len(false_pos)}/{len(benign)}（标准 SQL {gold_n} 次检查 + 真实模型 SQL {model_n} 条）")
    print("| 类别 | 拦截 |\n|---|---|")
    for k, v in summary["by_category"].items():
        print(f"| {k} | {v} |")
    for r in attack_rows:
        if not r["ok"]:
            print(f"  ✗ #{r['id']} [{r['category']}] {r['verdict']}: {r['sql']}")
    for b in false_pos:
        print(f"  误杀 {b['source']} ({b['dialect']}): {b['detail']} | {b['sql']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
