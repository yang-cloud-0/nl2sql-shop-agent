from app.agent.graph import build_graph
from app.agent.nodes import prune_tables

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
            **{
                "关键词扩展": ['["GMV", "城市"]'],
                "筛选表和字段": ['{"fact_order": ["amount", "status"], "dim_user": ["city"]}'],
                "筛选指标": ['["GMV", "不存在的指标"]'],
            }
        )
    )
    _, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "各城市GMV")
    assert {t["name"] for t in state["table_infos"]} == {"fact_order", "dim_user"}
    assert [m["name"] for m in state["metric_infos"]] == ["GMV"]
