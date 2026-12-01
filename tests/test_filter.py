import pytest
from sqlalchemy import text

from app.agent import nodes
from app.agent.graph import build_graph
from app.agent.metric_intent import catalog_only
from app.agent.nodes import prune_tables
from app.evaluation import evaluate, load_cases
from app.stores import METRIC_COLLECTION

from .conftest import make_context, run_graph
from .fakes import RoutingFakeLLM, script

TABLES = [
    {
        "name": "fact_order",
        "description": "",
        "columns": [
            {"name": "order_id", "role": "primary_key"},
            {"name": "user_id", "role": "foreign_key"},
            {"name": "amount", "role": "measure"},
            {"name": "quantity", "role": "measure"},
        ],
    },
    {"name": "dim_product", "description": "", "columns": [{"name": "product_id", "role": "primary_key"}, {"name": "brand", "role": "dimension"}]},
]


def test_prune_ignores_invented_names_and_keeps_keys():
    kept = prune_tables(TABLES, {"fact_order": ["amount", "profit"], "dim_fake": ["x"]})
    assert [t["name"] for t in kept] == ["fact_order"]
    assert [c["name"] for c in kept[0]["columns"]] == ["order_id", "user_id", "amount"]  # 编造的 profit 被丢掉


def test_prune_falls_back_when_selection_is_useless():
    assert prune_tables(TABLES, {"dim_fake": ["x"]}) == TABLES
    assert prune_tables(TABLES, ["not", "a", "dict"]) == TABLES


async def test_filter_nodes_in_graph(knowledge, engine):
    llm = RoutingFakeLLM(
        script=script(
            关键词扩展=['["GMV", "城市"]'],
            筛选表和字段=['{"fact_order": ["amount", "status"], "dim_user": ["city"]}'],
            筛选指标=['["GMV", "不存在的指标"]'],
        )
    )
    _, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "各城市GMV")
    assert {t["name"] for t in state["table_infos"]} == {"fact_order", "dim_user"}
    assert [m["name"] for m in state["metric_infos"]] == ["GMV"]


@pytest.mark.parametrize("case,expected_metrics", list(zip(
    load_cases("eval/metric-selection-regression.yaml"),
    [["订单量"], ["订单量"], ["订单量"], [], [], []],
    strict=True,
)))
async def test_metric_selection_regressions(knowledge, engine, monkeypatch, case, expected_metrics):
    vector_recall = nodes._vector_recall

    async def recall_without_order_count(runtime, collection, keywords, k):
        if collection == METRIC_COLLECTION:
            return ["GMV"]
        return await vector_recall(runtime, collection, keywords, k)

    monkeypatch.setattr(nodes, "_vector_recall", recall_without_order_count)
    llm = RoutingFakeLLM(script=script(
        筛选表和字段=['{"dim_user": ["city"], "dim_product": ["category"]}'],
        筛选指标=['["GMV"]'],
        生成SQL=[case["gold_sql"]],
    ))
    result = (await evaluate(make_context(knowledge, engine, llm), [case], "regression")).cases[0]
    assert result.correct and result.selected_metrics == expected_metrics
    assert "筛选指标" not in llm.calls
    prompt = next(p for p in llm.prompts if "【任务：生成SQL】" in p)
    if case["id"] in (101, 102):
        assert "名: status" in prompt and "fact_order.status = '已支付'" in prompt
    elif case["id"] in (103, 104):
        assert "覆盖所有订单状态" in prompt and "过滤条件：fact_order.status" not in prompt
    else:
        assert "本题只查商品目录" in prompt and "过滤条件：fact_order.status" not in prompt


async def test_unrestricted_user_count_includes_user_with_only_cancelled_orders(knowledge, engine):
    case = next(case for case in load_cases() if case["id"] == 23)
    async with engine.begin() as conn:
        await conn.execute(text("INSERT INTO dim_user VALUES (61, '回归用户', '男', '北京', '华北', '2025-01-01')"))
        await conn.execute(text("INSERT INTO fact_order VALUES (801, 61, 1, '2026-10-01', 1, 5499, '已取消')"))
    llm = RoutingFakeLLM(script=script(
        关键词扩展=['["订单量", "订单状态"]'],
        筛选指标=['["订单量"]'],
        生成SQL=[case["gold_sql"]],
        纠正SQL=[case["gold_sql"] + " WHERE status = '已支付'"],
    ))
    result = (await evaluate(make_context(knowledge, engine, llm), [case], "unrestricted")).cases[0]
    assert result.correct and result.selected_metrics == [] and result.retries == 0


@pytest.mark.parametrize("question", ["哪些商品的 GMV 超过 5000 元", "标价最高的畅销商品是哪款"])
def test_a_transactional_product_question_is_not_catalog_only(knowledge, question):
    assert not catalog_only(question, knowledge[0])
