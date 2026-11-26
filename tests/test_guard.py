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
        ("SELECT * FROM mysql.user", "不允许访问表"),
        ("SELECT city INTO new_table FROM dim_user", "不允许的操作"),
        ("SELECT SLEEP(10) FROM dim_user", "SLEEP"),
    ],
)
def test_unsafe_sql_is_rejected(sql, reason):
    with pytest.raises(UnsafeSQLError, match=reason):
        guard(sql)


def test_unparseable_sql_is_never_passed_through():
    # sqlglot 解析不了的写法（如 INTO OUTFILE）抛 ValueError：进入纠错，绝不会原样执行
    with pytest.raises(ValueError, match="解析失败"):
        guard("SELECT * INTO OUTFILE '/tmp/x' FROM dim_user")


async def test_blocked_sql_skips_correction_and_execution(knowledge, engine):
    llm = RoutingFakeLLM(script=script(**{"生成SQL": ["DELETE FROM fact_order WHERE 1=1"]}))
    events, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "把订单都删了")
    assert state["blocked"] and "已拦截" in state["error"]
    assert "纠正SQL" not in llm.calls  # 不交给模型"修"
    assert not any(e["step"] == "执行 SQL" for e in events)
