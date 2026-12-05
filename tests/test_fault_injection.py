"""故障注入：注入是确定性的；能被现有校验检出的故障会走纠错回边，修好后结果正确。"""
import pytest

from app.evaluation import evaluate, fault_summary
from app.fault_injection import inject

from .conftest import make_context
from .fakes import RoutingFakeLLM, script

GOLD = ("SELECT ROUND(SUM(o.amount), 2) FROM fact_order o JOIN dim_user u ON o.user_id = u.user_id "
        "WHERE o.status = '已支付' AND u.city = '北京'")
CASE = {"id": 1, "question": "2026 年北京已支付订单的 GMV", "gold_sql": GOLD}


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


@pytest.mark.parametrize("kind", ["bad_column", "syntax"])
async def test_injected_fault_is_detected_and_corrected(knowledge, engine, kind):
    llm = RoutingFakeLLM(script=script(生成SQL=[GOLD], 纠正SQL=[GOLD]))
    report = await evaluate(make_context(knowledge, engine, llm), [CASE], "t", sql_fault=kind)
    c = report.cases[0]
    assert c.fault == kind and c.detected and c.correct and c.retries == 1 and c.clean_correct
    s = fault_summary(report.cases)
    assert s["recovered"] == 1 and s["correct_without_retry"] == 0
