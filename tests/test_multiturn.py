from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agent.graph import build_graph

from .conftest import make_context, run_graph
from .fakes import RoutingFakeLLM, script

BEIJING_SQL = (
    "SELECT ROUND(SUM(o.amount), 2) AS GMV FROM fact_order o JOIN dim_user u ON o.user_id = u.user_id "
    "WHERE o.status = '已支付' AND u.city = '北京' AND o.order_date >= '2026-10-01' AND o.order_date < '2026-11-01'"
)
SOUTH_SQL = BEIJING_SQL.replace("u.city = '北京'", "u.region = '华南'")


async def test_follow_up_question_is_rewritten_with_history(knowledge, engine):
    llm = RoutingFakeLLM(
        script=script(**{"生成SQL": [BEIJING_SQL, SOUTH_SQL], "改写追问": ["华南大区 2026 年 10 月的 GMV 是多少"]})
    )
    graph = build_graph(checkpointer=InMemorySaver())
    ctx = make_context(knowledge, engine, llm)
    cfg = {"configurable": {"thread_id": "s1"}}
    _, first = await run_graph(graph, ctx, "北京 2026 年 10 月的 GMV", cfg)
    assert "改写追问" not in llm.calls  # 第一轮没有历史，不改写
    _, second = await run_graph(graph, ctx, "那华南呢", cfg)
    assert second["raw_question"] == "那华南呢" and second["question"].startswith("华南大区")
    rewrite_prompt = next(p for p in llm.prompts if "【任务：改写追问】" in p)
    assert "u.city = '北京'" in rewrite_prompt  # 上一轮 SQL 带进了改写提示词
    assert len(second["history"]) == 2
    assert first["result"]["rows"][0][0] != second["result"]["rows"][0][0]
    # 另一个会话互不影响
    _, other = await run_graph(graph, ctx, "北京 2026 年 10 月的 GMV", {"configurable": {"thread_id": "s2"}})
    assert len(other["history"]) == 1


async def test_ambiguous_metric_interrupts_and_resumes(knowledge, engine):
    clarify = '{"selected": [], "clarify": {"question": "销售额按哪个口径？", "options": ["GMV", "下单金额"]}}'
    llm = RoutingFakeLLM(
        script=script(
            **{
                "关键词扩展": ['["销售额"]'],
                "筛选指标": [clarify, clarify],
                "生成SQL": ["SELECT ROUND(SUM(amount), 2) AS 下单金额 FROM fact_order"],
            }
        )
    )
    graph = build_graph(checkpointer=InMemorySaver())
    ctx = make_context(knowledge, engine, llm)
    cfg = {"configurable": {"thread_id": "s3"}}
    await run_graph(graph, ctx, "今年销售额多少", cfg)
    snapshot = await graph.aget_state(cfg)
    assert snapshot.next == ("filter_metric",)  # 停在反问处
    assert snapshot.interrupts[0].value["options"] == ["GMV", "下单金额"]
    assert "生成SQL" not in llm.calls

    final = None
    async for mode, chunk in graph.astream(Command(resume="下单金额"), cfg, context=ctx, stream_mode=["values"]):
        final = chunk
    assert [m["name"] for m in final["metric_infos"]] == ["下单金额"]
    assert final["result"]["columns"] == ["下单金额"]
