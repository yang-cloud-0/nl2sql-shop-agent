"""取值校验：SQL 过了 EXPLAIN 之后，再检查 WHERE 里写的维度取值在库里是否真的存在。

来源：故障注入评测。把 '北京' 改成 '北京市'、'华南' 改成 '华南地区'，SQL 照样能执行，只是查出 0 或空，
用户看到的是一个“看起来正常”的错数。离线注入 33 道题，原有校验 0 道检出。

规则：
1. 只检查元数据里 sync_values: true 的字段（城市、大区、品牌、品类、商品名、状态、性别），
   这些字段的全部取值离线建库时已经写进取值索引，可以精确比对；
2. 只看“字段 = 常量”和“字段 IN (常量...)”，LIKE、范围条件不检查；
3. 取值不在索引里、但用户原话里出现了这个词（例如问“拉萨的订单量”而库里没有拉萨），
   说明是用户就想查这个值，结果为空是真实答案，不报错；
4. 报错时附上同字段的相近取值，交给纠错节点，复用已有的纠错回边和重试上限。

另外检查题干里明确写出的订单状态（“已支付”“成功购买”“已退款”“已取消”）有没有落到 SQL 的过滤条件上。
指标口径检查只覆盖选中了指标的题，问“多少笔已支付订单”时模型可能没选任何指标，这一步补上。
"""
from __future__ import annotations

import sqlglot

from ..meta import MetaRepository
from ..stores import ValueSearch
from .metric_check import _predicates

STATUS_WORDS = {"已支付": "已支付", "成功购买": "已支付", "购买成功": "已支付", "已退款": "已退款", "已取消": "已取消"}
NO_STATUS_LIMIT = ("不论订单状态", "不限订单状态", "订单状态不限", "不限状态", "所有订单", "全部订单", "含退款", "含取消")


async def unknown_values(sql: str, dialect: str, repo: MetaRepository, values: ValueSearch,
                         question: str) -> list[str]:
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        return []
    synced = {c.name.lower(): c.column_id for c in repo.columns.values() if c.sync_values}
    problems = []
    for col, vals in _predicates(tree).items():
        column_id = synced.get(col)
        if column_id is None:
            continue
        found = {h.value for h in await values.exact({column_id}, vals)}
        for val in sorted(vals - found):
            if val and val in question:
                continue  # 用户自己问的值，库里没有就是没有，空结果是正确答案
            near = [h.value for h in await values.search(val, 10) if h.column_id == column_id][:3]
            if not near:  # 相近取值按字符重合再找一次，覆盖“北京市”这类多一个字的写法
                near = [h.value for h in await values.exact({column_id}, {val[:i] for i in range(1, len(val))})][:3]
            hint = f"，该字段的相近取值：{'、'.join(near)}" if near else ""
            problems.append(f"{column_id} 的取值 {val!r} 在库里不存在{hint}")
    return problems


def missing_status_filter(sql: str, question: str, dialect: str) -> str | None:
    if any(word in question for word in NO_STATUS_LIMIT):
        return None
    wanted = {v for k, v in STATUS_WORDS.items() if k in question}
    if not wanted:
        return None
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        return None
    present = _predicates(tree, filters_only=True).get("status", set())
    lacking = sorted(wanted - present)
    if lacking:
        return "题目限定了订单状态，但 SQL 没有对应的过滤条件：" + "、".join(f"status = {v!r}" for v in lacking)
    return None
