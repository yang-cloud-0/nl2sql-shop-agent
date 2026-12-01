import pytest

from app.agent.metric_intent import purchaser_count_only
from app.agent.result_shape import directly_counts_order_rows, result_shape_notes
from app.db import run_query
from app.evaluation import evaluate, load_cases

from .conftest import make_context
from .fakes import RoutingFakeLLM, script

_BUYERS_CASE = next(case for case in load_cases() if case["id"] == 24)


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM fact_order",
    "SELECT COUNT(o.user_id) FROM fact_order o",
    "SELECT COUNT(DISTINCT o.order_id) FROM dim_product p JOIN fact_order o ON p.product_id = o.product_id",
])
def test_direct_order_counts_are_detected(sql):
    assert directly_counts_order_rows(sql, "sqlite")


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(DISTINCT o.user_id) FROM fact_order o",
    "SELECT COUNT(*) FROM (SELECT DISTINCT user_id FROM fact_order) AS buyers",
    "WITH buyers AS (SELECT user_id FROM fact_order GROUP BY user_id) SELECT COUNT(*) FROM buyers",
    "SELECT COUNT(*) FROM dim_user u WHERE EXISTS (SELECT 1 FROM fact_order o WHERE o.user_id = u.user_id)",
])
def test_alternative_unique_user_queries_can_execute(sql):
    assert not directly_counts_order_rows(sql, "sqlite")


async def test_counting_order_ids_for_a_buyer_question_goes_through_correction(knowledge, engine):
    gold = _BUYERS_CASE["gold_sql"]
    order_count = gold.replace("COUNT(DISTINCT o.user_id)", "COUNT(o.order_id)")
    wrong_count = await run_query(engine, order_count)
    user_count = await run_query(engine, gold)
    assert wrong_count["rows"][0][0] > user_count["rows"][0][0]

    llm = RoutingFakeLLM(script=script(
        关键词扩展=['["订单量", "华为 Mate 70"]'],
        筛选指标=['["订单量"]'],
        生成SQL=[order_count],
        纠正SQL=[gold],
    ))
    report = await evaluate(make_context(knowledge, engine, llm), [_BUYERS_CASE], "unique-buyers")
    result = report.cases[0]
    assert result.correct and result.retries == 1 and result.selected_metrics == []
    assert "COUNT(o.order_id)" in result.first_sql and "COUNT(DISTINCT o.user_id)" in result.sql
    correction = next(p for p in llm.prompts if "【任务：纠正SQL】" in p)
    assert "按 user_id 去重" in correction


def test_buyer_intent_does_not_override_counting_orders_or_users_without_purchases(knowledge):
    repo = knowledge[0]
    assert purchaser_count_only(_BUYERS_CASE["question"], repo)
    assert not purchaser_count_only("华为 Mate 70 有多少笔已支付订单", repo)
    assert not purchaser_count_only("成功购买过华为的用户数和订单量是多少", repo)
    assert not purchaser_count_only("一共有多少用户", repo)


def test_result_notes_respect_explicit_layout():
    assert result_shape_notes("男性和女性用户的 GMV 分别是多少")
    assert result_shape_notes("GMV 排名前 3 的城市和金额")
    assert result_shape_notes("2026 年每个月的退款订单数")
    assert result_shape_notes("男性和女性分别放在两列") == []
    assert result_shape_notes("每月退款订单数，只输出月份数字") == []


async def test_new_regression_queries_have_gold_results(engine):
    cases = load_cases("eval/result-shape-regression.yaml")
    assert len(cases) == 6
    for case in cases:
        result = await run_query(engine, case["gold_sql"])
        assert result["rows"], case["id"]
