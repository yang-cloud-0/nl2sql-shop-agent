"""故障注入：把模型生成的第一条 SQL 按固定规则改坏，检验校验 + 纠错回边能不能把它救回来。

为什么需要：真实评测里模型第一条 SQL 几乎都能通过校验，纠错回边一次都没被触发过，
“有纠错回边”只是代码里存在，没有数据证明它有用。故障注入相当于给纠错链路做的演练：
- 只改第一条 SQL（generate_sql 的输出），纠错节点的输出不改；
- 每种故障是确定性的语法树改写，同一条 SQL 每次改出来都一样，前后版本可以对比；
- 改不了的题（比如 SQL 里没有字符串取值）记为“不适用”，不计入分母。

五类故障，对应模型写 SQL 时的常见失误：
  bad_column  字段名写错（amount → order_amount）          数据库预检应报错
  bad_table   表名写错（dim_user → users）                 只读防护或预检应报错
  bad_value   取值写错（'北京' → '北京市'）                 SQL 能跑但查不到数据，需要取值校验
  drop_filter 漏了指标口径（删掉 status = '已支付'）         SQL 能跑但口径错，需要口径检查
  syntax      语法错误（删掉最后一个右括号）                  解析应报错
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp

KINDS = ["bad_column", "bad_table", "bad_value", "drop_filter", "syntax"]

COLUMN_TYPOS = {
    "amount": "order_amount", "city": "city_name", "category": "category_name", "status": "order_status",
    "brand": "brand_name", "region": "area", "order_date": "create_time", "quantity": "qty",
    "price": "unit_price", "gender": "sex", "register_date": "reg_date", "product_name": "goods_name",
}
TABLE_TYPOS = {"fact_order": "orders", "dim_user": "users", "dim_product": "products"}
VALUE_TYPOS = {
    "city": lambda v: v + "市",
    "region": lambda v: v + "地区",
    "brand": lambda v: {"苹果": "Apple", "华为": "HUAWEI", "小米": "Xiaomi"}.get(v, v + "品牌"),
    "category": lambda v: v + "类",
    "status": lambda v: {"已支付": "支付成功", "已退款": "退款成功", "已取消": "取消"}.get(v, v + "状态"),
    "product_name": lambda v: v.replace(" ", ""),
    "gender": lambda v: v + "性",
}


def _parse(sql: str, dialect: str):
    try:
        return sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return None


def _bad_column(tree):
    for col in tree.find_all(exp.Column):
        typo = COLUMN_TYPOS.get(col.name.lower())
        if typo:
            col.set("this", exp.to_identifier(typo))
            return tree
    return None


def _bad_table(tree):
    for table in tree.find_all(exp.Table):
        typo = TABLE_TYPOS.get(table.name.lower())
        if typo:
            table.set("this", exp.to_identifier(typo))
            return tree
    return None


def _bad_value(tree):
    """优先改维度取值（城市、品牌等）；只有订单状态可改时才改状态，避免和“漏口径”混在一起。"""
    candidates = []
    for node in tree.find_all(exp.EQ, exp.In):
        col = node.this if isinstance(node, exp.In) else node.left
        literals = node.expressions if isinstance(node, exp.In) else [node.right]
        if not isinstance(col, exp.Column) or col.name.lower() not in VALUE_TYPOS:
            continue
        for lit in literals:
            if isinstance(lit, exp.Literal) and lit.is_string:
                candidates.append((col.name.lower() == "status", col.name.lower(), lit))
    for _, name, lit in sorted(candidates, key=lambda c: c[0]):
        new = VALUE_TYPOS[name](lit.this)
        if new != lit.this:
            lit.replace(exp.Literal.string(new))
            return tree
    return None


def _drop_filter(tree):
    """删掉 WHERE 里第一个 status = '已支付'（GMV、订单量、客单价的口径条件）。"""
    for eq in tree.find_all(exp.EQ):
        if (isinstance(eq.left, exp.Column) and eq.left.name.lower() == "status"
                and isinstance(eq.right, exp.Literal) and eq.right.this == "已支付"
                and eq.find_ancestor(exp.Where) is not None):
            parent = eq.parent
            if isinstance(parent, exp.And):
                other = parent.right if parent.left is eq else parent.left
                parent.replace(other)
            elif isinstance(parent, exp.Paren) and isinstance(parent.parent, exp.And):
                grand = parent.parent
                grand.replace(grand.right if grand.left is parent else grand.left)
            elif isinstance(parent, exp.Where):
                parent.pop()
            else:
                continue
            return tree
    return None


def inject(sql: str, kind: str, dialect: str = "sqlite") -> str | None:
    """返回改坏后的 SQL；这道题不适用这类故障时返回 None。"""
    if kind == "syntax":
        i = sql.rfind(")")
        return sql[:i] + sql[i + 1:] if i >= 0 else None
    tree = _parse(sql, dialect)
    if tree is None:
        return None
    mutated = {"bad_column": _bad_column, "bad_table": _bad_table, "bad_value": _bad_value,
               "drop_filter": _drop_filter}[kind](tree)
    return mutated.sql(dialect=dialect) if mutated is not None else None
