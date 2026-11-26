"""SQL 只读防护：模型生成的 SQL 在 EXPLAIN 之前先过这一关。

只靠提示词里写"不要生成修改语句"是不够的——提示注入或模型失误都可能产出 DELETE。
所以在程序层用 sqlglot 解析成语法树再检查，而不是用正则匹配关键字（正则很容易被注释、大小写绕过）。

规则：
1. 只允许一条语句（防止 "SELECT 1; DROP TABLE x"）
2. 根节点必须是查询（SELECT / UNION），树里不能出现任何写操作或 SELECT ... INTO
3. 只能访问元数据里登记过的表（CTE 别名除外）
4. 禁止 SLEEP / BENCHMARK / LOAD_FILE 等危险函数
5. 没写 LIMIT 自动补上，写了超过上限的压到上限

数据库层还有第二道防线：在线查询使用只读账号（docker/mysql/02_readonly_user.sql）。
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

WRITE_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
    exp.Command, exp.Into, exp.Merge, exp.TruncateTable,
)
FORBIDDEN_FUNCS = {"SLEEP", "BENCHMARK", "LOAD_FILE", "GET_LOCK", "SYS_EXEC"}


class UnsafeSQLError(Exception):
    """违反只读规则。这类错误不进入纠错循环，直接拒绝。"""


def enforce_readonly(sql: str, dialect: str, allowed_tables: set[str], max_limit: int = 200) -> str:
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except ParseError as exc:
        raise ValueError(f"SQL 解析失败：{str(exc).splitlines()[0]}") from exc  # 语法错误：可以交给纠错
    if len(statements) != 1:
        raise UnsafeSQLError(f"只允许执行一条语句，收到 {len(statements)} 条")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeSQLError(f"只允许查询语句，收到 {tree.key.upper()}")
    bad = tree.find(*WRITE_NODES)
    if bad is not None:
        raise UnsafeSQLError(f"查询中包含不允许的操作：{bad.key.upper()}")

    for func in tree.find_all(exp.Func):
        name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).upper()
        if name in FORBIDDEN_FUNCS:
            raise UnsafeSQLError(f"禁止调用函数 {name}")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if name and name not in cte_names and name not in allowed_tables:
            raise UnsafeSQLError(f"不允许访问表 {table.name}")

    limit = tree.args.get("limit")
    if limit is None:
        tree = tree.limit(max_limit)
    else:
        try:
            if int(limit.expression.name) > max_limit:
                tree = tree.limit(max_limit)
        except (AttributeError, ValueError):
            tree = tree.limit(max_limit)
    return tree.sql(dialect=dialect)
