from app.agent.graph import build_graph

from .conftest import make_context, run_graph
from .fakes import RoutingFakeLLM, script


async def test_three_way_recall_dedup_and_key_columns(knowledge, engine):
    llm = RoutingFakeLLM(script=script(**{"关键词扩展": ['["GMV", "华南", "大区"]']}))
    events, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "华南大区的GMV")
    assert "GMV" in state["metric_hits"]
    assert {"column_id": "dim_user.region", "value": "华南"} in state["value_hits"]
    tables = {t["name"]: t for t in state["table_infos"]}
    assert {"fact_order", "dim_user"} <= set(tables)
    all_ids = [c["column_id"] for t in state["table_infos"] for c in t["columns"]]
    assert len(all_ids) == len(set(all_ids))  # 按 column_id 去重
    # 补齐主外键：两张表才能 JOIN
    assert {"fact_order.user_id", "dim_user.user_id"} <= set(all_ids)
    region = next(c for c in tables["dim_user"]["columns"] if c["name"] == "region")
    assert region["values"] == ["华南"]  # 命中的取值挂在字段上，提示词里会带给模型
    # 三路召回都上报了进度
    steps = {e["step"] for e in events}
    assert {"召回字段", "召回指标", "召回字段取值", "合并召回结果"} <= steps
