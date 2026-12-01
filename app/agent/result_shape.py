"""从问题提取明确的返回形式，并检查常见的订单数与用户数混淆。"""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

_GENDER_BREAKDOWN = re.compile(r"男性和女性|男女性别|男女(?:用户)?(?:的|分别)|按性别|各性别|不同性别")
_TOP_ENTITIES = re.compile(r"排名[前后]\s*[0-9一二三四五六七八九十]+")
_MONTHLY = re.compile(r"每(?:个)?月|按月|逐月")


def result_shape_notes(question: str) -> list[str]:
    notes = []
    if _GENDER_BREAKDOWN.search(question) and not re.search(r"两列|横向|各列", question):
        notes.append("按性别分别统计时，返回性别和指标值两列，按性别分组，每种性别一行。")
    if _TOP_ENTITIES.search(question):
        notes.append("排名题用指标排序。只问哪些对象时只返回对象名称，用户明确要求显示的指标值和名次照常返回。")
    if _MONTHLY.search(question) and not re.search(r"只(?:显示|输出)月份|月份数字|跨年合并", question):
        notes.append("按月汇总时，月份返回 YYYY-MM（含年份和两位月份），按同一表达式分组。")
    return notes


def directly_counts_order_rows(sql: str, dialect: str) -> bool:
    """识别直接计订单行或订单 ID，放行先去重再计数等结构。"""
    tree = sqlglot.parse_one(sql, read=dialect)
    if not isinstance(tree, exp.Select):
        return False
    sources = [j.this for j in tree.args.get("joins", [])]
    if from_clause := tree.args.get("from_"):
        sources.append(from_clause.this)
    if not any(isinstance(source, exp.Table) and source.name.lower() == "fact_order" for source in sources):
        return False
    for selected in tree.selects:
        aggregate = selected.unalias()
        if not isinstance(aggregate, exp.Count):
            continue
        if isinstance(aggregate.this, (exp.Star, exp.Column)):
            return True
        if isinstance(aggregate.this, exp.Distinct) and any(
            isinstance(col, exp.Column) and col.name.lower() == "order_id" for col in aggregate.this.expressions
        ):
            return True
    return False
