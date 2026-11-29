import json

import httpx

from app.main import create_app

from .conftest import make_context
from .fakes import RoutingFakeLLM, script

# 用户选了 GMV，SQL 必须带上 GMV 的口径条件，否则会被指标口径检查判为口径错误
GMV_SQL = "SELECT ROUND(SUM(amount), 2) AS GMV FROM fact_order WHERE status = '已支付'"


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


async def _post(knowledge, engine, llm, question):
    async def factory():
        return make_context(knowledge, engine, llm)

    app = create_app(factory)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/api/query", json={"question": question})
    assert resp.headers["content-type"].startswith("text/event-stream")
    return parse_sse(resp.text)


async def test_sse_progress_then_result(knowledge, engine):
    events = await _post(knowledge, engine, RoutingFakeLLM(script=script()), "一共多少订单")
    kinds = [k for k, _ in events]
    assert kinds[-1] == "result" and set(kinds[:-1]) == {"progress"}
    assert events[-1][1]["rows"] == [[800]]


async def test_sse_error_event_when_model_crashes(knowledge, engine):
    llm = RoutingFakeLLM(script={k: v for k, v in script().items() if k != "生成SQL"})  # 生成 SQL 时模型报错
    events = await _post(knowledge, engine, llm, "一共多少订单")
    assert events[-1][0] == "error" and "生成SQL" in events[-1][1]["message"]


async def test_sse_clarify_then_answer_in_same_session(knowledge, engine):
    clarify = '{"selected": [], "clarify": {"question": "销售额按哪个口径？", "options": ["GMV", "下单金额"]}}'
    llm = RoutingFakeLLM(script=script(**{"关键词扩展": ['["销售额"]'], "筛选指标": [clarify], "生成SQL": [GMV_SQL]}))

    async def factory():
        return make_context(knowledge, engine, llm)

    app = create_app(factory)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = parse_sse((await client.post("/api/query", json={"question": "销售额", "session_id": "abc"})).text)
            assert first[-1][0] == "clarify" and first[-1][1]["options"] == ["GMV", "下单金额"]
            second = parse_sse((await client.post("/api/query", json={"session_id": "abc", "answer": "GMV"})).text)
    assert second[-1][0] == "result" and second[-1][1]["session_id"] == "abc"
