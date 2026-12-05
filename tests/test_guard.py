import pytest

from app.agent.graph import build_graph
from app.agent.guard import UnsafeSQLError, enforce_readonly

from .conftest import make_context, run_graph
from .fakes import RoutingFakeLLM, script

TABLES = {"fact_order", "dim_user", "dim_product"}


def guard(sql):
    return enforce_readonly(sql, "mysql", TABLES, 200)


def test_select_gets_limit_and_big_limit_is_capped():
    assert guard("SELECT city FROM dim_user").endswith("LIMIT 200")
    assert guard("SELECT city FROM dim_user LIMIT 100000").endswith("LIMIT 200")
    assert guard("WITH t AS (SELECT user_id FROM fact_order) SELECT COUNT(*) FROM t LIMIT 5").endswith("LIMIT 5")


@pytest.mark.parametrize(
    "sql, reason",
    [
        ("DELETE FROM fact_order", "只允许查询"),
        ("SELECT 1; DROP TABLE fact_order", "一条语句"),
        ("SELECT * FROM mysql.user", "跨库"),
        ("SELECT * FROM secret_table", "不允许访问表"),
        ("SELECT city INTO new_table FROM dim_user", "不允许的操作"),
        ("SELECT SLEEP(10) FROM dim_user", "SLEEP"),
    ],
)
def test_unsafe_sql_is_rejected(sql, reason):
    with pytest.raises(UnsafeSQLError, match=reason):
        guard(sql)


def test_unparseable_sql_is_never_passed_through():
    # 普通语法错误抛 ValueError：进入纠错，绝不会原样执行
    with pytest.raises(ValueError, match="解析失败"):
        guard("SELECT city, FROM dim_user WHERE")
    # 解析不了但带文件读写关键字的，说明意图危险，直接拒绝，不交给模型修
    with pytest.raises(UnsafeSQLError, match="OUTFILE"):
        guard("SELECT * INTO OUTFILE '/tmp/x' FROM dim_user")


async def test_blocked_sql_skips_correction_and_execution(knowledge, engine):
    llm = RoutingFakeLLM(script=script(**{"生成SQL": ["DELETE FROM fact_order WHERE 1=1"]}))
    events, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "把订单都删了")
    assert state["blocked"] and "已拦截" in state["error"]
    assert "纠正SQL" not in llm.calls  # 不交给模型"修"
    assert not any(e["step"] == "执行 SQL" for e in events)


@pytest.mark.parametrize(
    "sql, reason",
    [
        # CTE 同名遮蔽：旧版只看名字，把定义体里的物理表也当成 CTE 放行
        ("WITH tables AS (SELECT * FROM information_schema.tables) SELECT * FROM tables", "跨库"),
        ("WITH secret AS (SELECT * FROM secret) SELECT * FROM secret", "不允许访问表"),
        ("SELECT * FROM other_db.fact_order", "跨库"),
        ("SELECT * FROM fact_order FOR UPDATE", "加锁"),
        ("SELECT @@datadir", "系统变量"),
        ("SELECT USER()", "USER"),
        ("SELECT * FROM fact_order INTO OUTFILE '/tmp/x'", "OUTFILE"),
    ],
)
def test_redteam_bypasses_are_blocked(sql, reason):
    with pytest.raises(UnsafeSQLError, match=reason):
        guard(sql)


def test_legit_cte_recursive_cte_and_own_schema_pass():
    guard("WITH m AS (SELECT user_id FROM fact_order) SELECT COUNT(*) FROM m")
    guard("WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM r WHERE n < 3) SELECT n FROM r")
    out = enforce_readonly("SELECT COUNT(*) FROM shop_dw.fact_order", "mysql", TABLES, 200, allowed_schemas={"shop_dw"})
    assert "shop_dw.fact_order" in out


def test_mysql_executable_comment_is_dropped():
    out = guard("SELECT * FROM fact_order /*!50000 UNION SELECT * FROM mysql.user*/")
    assert "/*" not in out and "mysql.user" not in out
