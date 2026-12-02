"""指标口径检查：SQL 通过语法和 EXPLAIN 校验后，再检查指标的过滤条件有没有带上。

来源：40 题评测里 9 道错题，有 4 道（#4、#25、#29、#34）SQL 都能执行，错在漏了指标口径的过滤条件——
元数据里“订单量”的口径是 status = '已支付'，模型生成时没加，把退款、取消的订单也算了进去。
这类错误数据库不会报错，EXPLAIN 也查不出来，只能用元数据里的口径去对照。

做法：
1. 把指标的 condition（如 fact_order.status = '已支付'）解析成 (字段名, 取值集合)，只看字段名、
   忽略表名和别名（SQL 里常写成 o.status）。
2. 在 SQL 语法树里找同一字段上的等值 / IN 条件，WHERE、CASE WHEN、ON 里出现都算。
3. 用户明确要别的取值时不强加口径：SQL 里已经写了 status = '已退款'，说明问的就是退款订单，
   这时跳过检查，避免“为了符合口径”把用户的本意改掉。
4. 检查失败不直接报错给用户，而是作为校验错误交给纠错节点，复用已有的纠错回边和重试上限。

刻意只支持 “字段 = 值 / 字段 IN (...)” 这种简单口径：元数据里的条件都是这种形式，
更复杂的条件（范围、OR 组合）不做检查，宁可漏检，也不误判正确的 SQL。
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp


def _column_name(node: exp.Expression) -> str | None:
    return node.name.lower() if isinstance(node, exp.Column) and node.name else None


def _literal(node: exp.Expression) -> str | None:
    return str(node.this) if isinstance(node, exp.Literal) else None


def _is_filter(node: exp.Expression) -> bool:
    """只认可 WHERE、JOIN ON 和 CASE WHEN 中的正向条件。"""
    while (parent := node.parent) is not None:
        if isinstance(parent, (exp.Not, exp.Select)):
            return False
        if isinstance(parent, exp.Where):
            return True
        if isinstance(parent, exp.Join):
            return node.arg_key == "on"
        if isinstance(parent, exp.If):
            return node.arg_key == "this" and isinstance(parent.parent, exp.Case)
        node = parent
    return False


def _predicates(tree: exp.Expression, *, filters_only: bool = False) -> dict[str, set[str]]:
    """收集树里所有 “字段 = 常量” / “字段 IN (常量...)”：字段名 → 出现过的取值。"""
    found: dict[str, set[str]] = {}
    for eq in tree.find_all(exp.EQ):
        if filters_only and not _is_filter(eq):
            continue
        col, val = _column_name(eq.left), _literal(eq.right)
        if col is None:  # 也可能写成 '已支付' = status
            col, val = _column_name(eq.right), _literal(eq.left)
        if col and val is not None:
            found.setdefault(col, set()).add(val)
    for node in tree.find_all(exp.In):
        if filters_only and not _is_filter(node):
            continue
        col = _column_name(node.this)
        vals = {v for v in (_literal(e) for e in node.expressions) if v is not None}
        if col and vals:
            found.setdefault(col, set()).update(vals)
    return found


def parse_condition(condition: str, dialect: str = "mysql") -> tuple[str, set[str]] | None:
    """把元数据里的口径条件解析成 (字段名, 允许的取值)；不是简单等值 / IN 条件时返回 None。"""
    if not condition or not condition.strip():
        return None
    try:
        node = sqlglot.parse_one(condition, read=dialect).unnest()
    except sqlglot.errors.ParseError:
        return None
    if not isinstance(node, (exp.EQ, exp.In)):
        return None
    preds = _predicates(node)
    if len(preds) != 1:
        return None
    (col, vals), = preds.items()
    return col, vals


def missing_conditions(sql: str, metric_infos: list[dict], dialect: str = "mysql") -> list[str]:
    """返回 SQL 漏掉的指标口径说明；全部满足（或无法检查）时返回空列表。"""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        return []  # 语法问题交给前面的校验，这里不重复报错
    preds = _predicates(tree, filters_only=True)
    problems = []
    for m in metric_infos:
        parsed = parse_condition(m.get("condition", ""), dialect)
        if parsed is None:
            continue
        col, required = parsed
        present = preds.get(col, set())
        if present & required:
            continue  # 口径已带上
        if present:
            continue  # 用户明确筛选了同一字段的其他取值（如“已退款”），尊重用户意图
        problems.append(f"指标「{m['name']}」的口径要求 {m['condition']}，但 SQL 中没有这个条件")
    return problems


def missing_product_filters(sql: str, product_scope: dict[str, str], dialect: str) -> list[str]:
    """明确的商品范围必须保留两个正向条件，额外品类也会扩大统计范围。"""
    if not product_scope:
        return []
    predicates = _predicates(sqlglot.parse_one(sql, read=dialect), filters_only=True)
    return [f"dim_product.{column} = {value!r}" for column, value in product_scope.items()
            if predicates.get(column) != {value}]
