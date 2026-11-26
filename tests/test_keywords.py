from app.agent.graph import build_graph

from .conftest import make_context, run_graph
from .fakes import RoutingFakeLLM, script


async def test_keywords_merge_jieba_and_llm_expansion(knowledge, engine):
    llm = RoutingFakeLLM(script=script(**{"关键词扩展": ['```json\n["GMV", "成交额", "北京"]\n```']}))
    events, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "北京上个月销售额多少")
    kws = state["keywords"]
    assert kws[0] == "北京上个月销售额多少" and "销售额" in kws and "GMV" in kws
    assert len(kws) == len(set(kws))
    assert [e["status"] for e in events if e["step"] == "抽取关键词"] == ["running", "success"]


async def test_keyword_expansion_failure_falls_back(knowledge, engine):
    llm = RoutingFakeLLM(script=script(**{"关键词扩展": ["抱歉我不知道"]}))
    _, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "各品类订单量")
    assert "订单量" in state["keywords"]
