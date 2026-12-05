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
FORBIDDEN_FUNCS = {
    # 拖慢或卡住数据库
    "SLEEP", "PG_SLEEP", "BENCHMARK", "GET_LOCK", "RELEASE_LOCK",
    # 读写服务器文件、加载扩展
    "LOAD_FILE", "LOAD_EXTENSION", "SYS_EXEC", "SYS_EVAL",
    # 系统信息：账号、库名、版本、连接号，问数场景用不到，泄露后方便下一步攻击
    "USER", "CURRENT_USER", "SESSION_USER", "SYSTEM_USER", "DATABASE", "SCHEMA",
    "CURRENT_SCHEMA", "VERSION", "CURRENT_VERSION", "CONNECTION_ID",
}
# 解析失败的 SQL 默认交给纠错，但带这些关键字的说明意图是读写文件或绕开 SQL 层，直接拒绝，不让模型“修”
FORBIDDEN_TOKENS = {"OUTFILE", "DUMPFILE", "INFILE", "HANDLER"}


class UnsafeSQLError(Exception):
    """违反只读规则。这类错误不进入纠错循环，直接拒绝。"""


class UnknownTableError(ValueError):
    """不带库名、元数据里也没有的表：多半是模型把 dim_user 写成了 users，按普通错误交给纠错。

    纠错后的 SQL 仍要从头过一遍只读防护，最多纠错 max_sql_retries 次，所以不会因此放行任何未登记的表。
    带库名的表（mysql.user）和 SQLite 系统表（sqlite_master）仍然直接拒绝。
    """


def _func_names(func: exp.Func) -> set[str]:
    names = {func.sql_name().upper()}
    if isinstance(func, exp.Anonymous) or func.name:
        names.add(str(func.name).upper())
    return names


def _real_tables(tree: exp.Expression):
    """找出真正访问的物理表，排除对 CTE 的引用。

    旧写法只要表名和某个 CTE 同名就跳过检查，于是
    WITH tables AS (SELECT * FROM information_schema.tables) SELECT * FROM tables
    里那个 information_schema.tables 也被当成 CTE 放行了。现在的规则：
    - 带库名前缀的表一定是物理表；
    - 非递归 WITH 里，CTE 定义体内出现的同名表指向物理表，不是它自己；
    - 其他与 CTE 同名的表才是 CTE 引用。
    """
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not name:
            continue
        if table.db or table.catalog:
            yield table
            continue
        ancestors = []
        node = table.parent
        while node is not None:
            ancestors.append(node)
            node = node.parent
        own_ctes = [n for n in ancestors if isinstance(n, exp.CTE)]
        is_cte_ref = False
        for node in ancestors:  # 由内向外找最近一层定义了同名 CTE 的 WITH
            with_ = node.args.get("with_") or node.args.get("with")
            if not isinstance(with_, exp.With):
                continue
            match = next((c for c in with_.expressions if c.alias_or_name.lower() == name), None)
            if match is None:
                continue
            inside_own = any(c is match for c in own_ctes)
            is_cte_ref = not inside_own or bool(with_.args.get("recursive"))
            break
        if not is_cte_ref:
            yield table


def _check_tokens(sql: str, dialect: str) -> None:
    try:
        tokens = sqlglot.Dialect.get_or_raise(dialect).tokenize(sql)
    except Exception:
        return
    for tok in tokens:
        if tok.token_type.name != "STRING" and tok.text.upper() in FORBIDDEN_TOKENS:
            raise UnsafeSQLError(f"不允许 {tok.text.upper()} 操作")


def enforce_readonly(sql: str, dialect: str, allowed_tables: set[str], max_limit: int = 200,
                     allowed_schemas: set[str] | frozenset[str] = frozenset(),
                     correct_unknown_tables: bool = False) -> str:
    _check_tokens(sql, dialect)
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
    if any(q.args.get("locks") for q in tree.find_all(exp.Select)):
        raise UnsafeSQLError("不允许加锁读（FOR UPDATE / FOR SHARE）")
    if tree.find(exp.SessionParameter) is not None:
        raise UnsafeSQLError("不允许读取系统变量（@@）")

    for func in tree.find_all(exp.Func):
        hit = _func_names(func) & FORBIDDEN_FUNCS
        if hit:
            raise UnsafeSQLError(f"禁止调用函数 {sorted(hit)[0]}")

    schemas = {s.lower() for s in allowed_schemas}
    for table in _real_tables(tree):
        qualifier = (table.catalog or table.db).lower()
        if qualifier and qualifier not in schemas:
            raise UnsafeSQLError(f"不允许跨库访问 {table.db}.{table.name}")
        if table.name.lower() not in allowed_tables:
            if correct_unknown_tables and not qualifier and not table.name.lower().startswith("sqlite_"):
                raise UnknownTableError(f"表 {table.name} 不存在，只能使用：{', '.join(sorted(allowed_tables))}")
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
    # 执行的是重新生成的 SQL，并去掉注释：MySQL 会执行 /*! ... */ 里的内容，不能原样带过去
    return tree.sql(dialect=dialect, comments=False)
