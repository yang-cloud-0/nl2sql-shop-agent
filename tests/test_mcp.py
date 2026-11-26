import json

from mcp.shared.memory import create_connected_server_and_client_session

from app.mcp_server import build_server

from .conftest import make_context
from .fakes import RoutingFakeLLM, script


def _payload(result):
    return json.loads(result.content[0].text)


async def test_mcp_tools_over_protocol(knowledge, engine):
    clarify = '{"selected": [], "clarify": {"question": "销售额按哪个口径？", "options": ["GMV", "下单金额"]}}'
    llm = RoutingFakeLLM(script=script(**{"关键词扩展": ['["销售额"]'], "筛选指标": [clarify]}))

    async def factory():
        return make_context(knowledge, engine, llm)

    server = build_server(factory)
    # 走真实的 MCP 协议（内存管道连接 client / server），不是直接调函数
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        tools = {t.name for t in (await client.list_tools()).tools}
        assert tools == {"list_tables", "list_metrics", "query_data"}
        metrics = _payload(await client.call_tool("list_metrics", {}))
        assert metrics["GMV"]["过滤条件"] == "fact_order.status = '已支付'"
        first = _payload(await client.call_tool("query_data", {"question": "销售额多少", "session_id": "m1"}))
        assert first["status"] == "clarify" and first["options"] == ["GMV", "下单金额"]
        second = _payload(await client.call_tool("query_data", {"session_id": "m1", "answer": "GMV"}))
        assert second["status"] == "ok" and second["rows"] == [[800]]
