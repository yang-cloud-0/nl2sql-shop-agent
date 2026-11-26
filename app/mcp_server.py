"""把问数能力封装成 MCP Server，让 Claude Desktop、Cursor 等 MCP 客户端直接调用。

工具：
- list_tables：列出可查询的表与字段（来自元数据，不连业务库）
- list_metrics：列出指标及口径
- query_data：自然语言问数。口径有歧义时返回 status=clarify，客户端带上 session_id 和 answer 再调一次

启动（stdio）：python -m app.mcp_server
Claude Desktop 配置示例见 README。
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp.server.fastmcp import FastMCP

from .agent.graph import build_graph
from .agent.state import Context


def build_server(context_factory: Callable[[], Awaitable[Context]]) -> FastMCP:
    mcp = FastMCP("shop-nl2sql", instructions="电商经营数据问数：先 list_metrics 了解口径，再用 query_data 提问。")
    holder: dict[str, Any] = {}

    async def ready() -> tuple[Context, Any]:
        if "ctx" not in holder:  # 第一次调用时再连数据库和向量库，启动 MCP 进程不依赖外部服务
            holder["ctx"] = await context_factory()
            holder["graph"] = build_graph(checkpointer=InMemorySaver(), max_retries=holder["ctx"].settings.max_sql_retries)
        return holder["ctx"], holder["graph"]

    @mcp.tool()
    async def list_tables() -> dict:
        """列出可查询的表、字段及其业务含义。"""
        ctx, _ = await ready()
        return {
            t.name: {"说明": t.description, "字段": {c.name: c.description for c in t.columns}}
            for t in ctx.repo.tables.values()
        }

    @mcp.tool()
    async def list_metrics() -> dict:
        """列出所有指标的计算口径。"""
        ctx, _ = await ready()
        return {m.name: {"说明": m.description, "表达式": m.expression, "过滤条件": m.condition} for m in ctx.repo.metrics.values()}

    @mcp.tool()
    async def query_data(question: str = "", session_id: str = "default", answer: str = "") -> dict:
        """用自然语言查询电商经营数据，返回生成的 SQL 和结果（最多 200 行）。

        question: 问题，例如"各大区上个月的 GMV"；同一 session_id 下可以追问"那华南呢"
        answer: 上一次返回 status=clarify 时，从 options 里选一个填在这里，question 留空
        """
        ctx, graph = await ready()
        config = {"configurable": {"thread_id": f"mcp:{session_id}"}}
        payload = Command(resume=answer) if answer else {"question": question}
        final: dict = {}
        async for mode, chunk in graph.astream(payload, config=config, context=ctx, stream_mode=["values", "updates"]):
            if mode == "updates" and "__interrupt__" in chunk:
                return {"status": "clarify", "session_id": session_id, **chunk["__interrupt__"][0].value}
            if mode == "values":
                final = chunk
        if final.get("error"):
            return {"status": "error", "message": final["error"], "sql": final.get("sql")}
        return {"status": "ok", "question": final.get("question"), "sql": final.get("sql"), **final.get("result", {})}

    return mcp


def main() -> None:
    from .main import default_context

    build_server(default_context).run("stdio")


if __name__ == "__main__":
    main()
