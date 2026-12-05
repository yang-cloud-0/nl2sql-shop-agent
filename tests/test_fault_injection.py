"""故障注入与取值校验：注入的错误能被检出、交给纠错、修好后结果正确。"""
import pytest

from app.agent.value_check import missing_status_filter, unknown_values
from app.evaluation import evaluate, fault_summary
from app.fault_injection import inject

from .conftest import make_context
from .fakes import RoutingFakeLLM, script

GOLD = ("SELECT ROUND(SUM(o.amount), 2) FROM fact_order o JOIN dim_user u ON o.user_id = u.user_id "
        "WHERE o.status = '已支付' AND u.city = '北京'")


@pytest.mark.parametrize("kind, expect", [
    ("bad_column", "order_amount"),
    ("bad_table", "orders"),
    ("bad_value", "'北京市'"),
    ("syntax", "ROUND(SUM(o.amount), 2 FROM"),
])
def test_inject_is_deterministic(kind, expect):
    assert expect in inject(GOLD, kind)
    assert inject(GOLD, kind) == inject(GOLD, kind)


def test_drop_filter_removes_only_paid_condition():
    out = inject(GOLD, "drop_filter")
    assert "已支付" not in out and "'北京'" in out
    assert inject("SELECT COUNT(*) FROM dim_user", "drop_filter") is None


async def test_unknown_value_is_flagged_with_suggestion(knowledge):
    repo, _, values, _ = knowledge
    problems = await unknown_values(inject(GOLD, "bad_value"), "sqlite", repo, values, "北京的 GMV")
    assert problems and "北京市" in problems[0] and "北京" in problems[0].split("相近取值")[1]


async def test_value_user_asked_for_is_not_flagged(knowledge):
    repo, _, values, _ = knowledge
    sql = "SELECT COUNT(*) FROM dim_user WHERE city = '拉萨'"
    assert await unknown_values(sql, "sqlite", repo, values, "拉萨有多少用户") == []


def test_status_written_in_question_must_be_filtered():
    assert missing_status_filter("SELECT COUNT(*) FROM fact_order", "一共有多少笔已支付订单", "sqlite")
    assert not missing_status_filter("SELECT COUNT(*) FROM fact_order WHERE status = '已支付'", "多少笔已支付订单", "sqlite")
    assert not missing_status_filter("SELECT COUNT(*) FROM fact_order", "有多少用户下过单（不论订单状态）", "sqlite")


@pytest.mark.parametrize("kind", ["bad_value", "bad_table", "bad_column", "syntax", "drop_filter"])
async def test_injected_fault_is_detected_and_corrected(knowledge, engine, kind):
    case = {"id": 1, "question": "2026 年北京已支付订单的 GMV", "gold_sql": GOLD}
    llm = RoutingFakeLLM(script=script(生成SQL=[GOLD], 纠正SQL=[GOLD]))
    report = await evaluate(make_context(knowledge, engine, llm), [case], "t", sql_fault=kind)
    c = report.cases[0]
    assert c.fault == kind and c.detected and c.correct and c.retries == 1 and c.clean_correct
    s = fault_summary(report.cases)
    assert s["recovered"] == 1 and s["correct_without_retry"] == 0


async def test_unknown_table_blocked_when_old_rule_is_on(knowledge, engine):
    case = {"id": 1, "question": "2026 年北京已支付订单的 GMV", "gold_sql": GOLD}
    ctx = make_context(knowledge, engine, RoutingFakeLLM(script=script(生成SQL=[GOLD], 纠正SQL=[GOLD])))
    ctx.settings.correct_unknown_tables = False
    report = await evaluate(ctx, [case], "t", sql_fault="bad_table")
    assert report.cases[0].blocked and not report.cases[0].correct
