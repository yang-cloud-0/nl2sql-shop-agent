import pytest

from app.agent.metric_check import missing_product_filters
from app.agent.product_scope import recall_product_scope
from app.evaluation import evaluate, load_cases

from .conftest import make_context
from .fakes import RoutingFakeLLM, script

_CASES = {case["id"]: case for case in load_cases("eval/category-regression.yaml")}
_SCOPE = {"brand": "苹果", "category": "手机"}
_TABLE_SELECTION = '{"fact_order": ["status", "order_date", "amount"], "dim_product": ["brand"]}'


@pytest.mark.parametrize("question,expected", [
    ("苹果手机的订单量", _SCOPE),
    ("苹果品牌的电脑的订单量", {"brand": "苹果", "category": "电脑"}),
    ("这段时间的苹果电脑 GMV", {"brand": "苹果", "category": "电脑"}),
    ("苹果品牌的全部品类订单数", {}),
    ("苹果手机和电脑合计", {}),
    ("苹果品牌排除手机后的订单数", {}),
    ("苹果耳机的订单数", {}),
])
async def test_recognizes_only_explicit_indexed_product_scope(knowledge, question, expected):
    assert await recall_product_scope(question, knowledge[2]) == expected


@pytest.mark.parametrize("predicate", [
    "brand = '苹果'",
    "brand = '苹果' AND category = '电脑'",
    "brand = '苹果' AND category IN ('手机', '电脑')",
    "brand = '苹果' AND NOT category = '手机'",
])
def test_rejects_missing_or_wrong_category(predicate):
    sql = f"SELECT category = '手机' FROM dim_product WHERE {predicate}"
    assert missing_product_filters(sql, _SCOPE, "sqlite") == ["dim_product.category = '手机'"]


def test_accepts_aliased_positive_product_filters():
    sql = "SELECT p.product_id FROM dim_product p WHERE '苹果' = p.brand AND p.category IN ('手机')"
    assert missing_product_filters(sql, _SCOPE, "sqlite") == []


async def test_preserves_category_after_model_prunes_it_and_checks_the_sql(knowledge, engine, monkeypatch):
    case = _CASES[401]
    gold = case["gold_sql"]
    broad = gold.replace(" AND p.category = '手机'", "")

    async def empty_fuzzy_recall(keyword, top_k):
        return []

    monkeypatch.setattr(knowledge[2], "search", empty_fuzzy_recall)
    llm = RoutingFakeLLM(script=script(
        关键词扩展=['["订单数"]'],
        筛选表和字段=[_TABLE_SELECTION],
        生成SQL=[broad],
        纠正SQL=[gold],
    ))
    result = (await evaluate(make_context(knowledge, engine, llm), [case], "product-scope", trace_context=True)).cases[0]
    assert result.correct and result.retries == 1
    assert result.context_trace["product_scope"] == _SCOPE
    assert result.context_trace["selected_tables"]["dim_product"]["category"] == ["手机"]
    prompt = next(p for p in llm.prompts if "【任务：纠正SQL】" in p)
    assert "dim_product.category = '手机'" in prompt


async def test_new_turn_can_remove_category_without_residue(knowledge, engine):
    cases = [_CASES[404], _CASES[406]]
    llm = RoutingFakeLLM(script=script(
        关键词扩展=['["苹果", "GMV"]'],
        筛选表和字段=[_TABLE_SELECTION],
        筛选指标=['["GMV"]'],
        生成SQL=[case["gold_sql"] for case in cases],
        改写追问=["2026 年 4 月至 6 月苹果品牌全部品类的 GMV"],
    ))
    report = await evaluate(make_context(knowledge, engine, llm), cases, "clear-product-scope", trace_context=True)
    first, second = report.cases
    assert first.correct and first.context_trace["product_scope"] == _SCOPE
    assert second.correct and second.context_trace["product_scope"] == {} and second.retries == 0
