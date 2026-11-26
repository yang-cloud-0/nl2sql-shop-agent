"""FastAPI 入口：POST /api/query 以 SSE 推送三类消息。

- event: progress  每个节点的 running / success / error
- event: result    最终 SQL 与查询结果
- event: error     任何失败（模型、数据库、校验），带可读的错误信息
- event: clarify   口径有歧义时的反问；前端带上 session_id 和 answer 再请求一次即可继续

多轮：同一个 session_id 的请求共享 checkpointer 里的状态（历史问题与 SQL），支持"那华南呢"这类追问。

启动：uvicorn app.main:app --reload
"""
from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field, model_validator

from .agent.graph import build_graph
from .agent.state import Context

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class QueryRequest(BaseModel):
    question: str | None = Field(default=None, max_length=500)
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex, max_length=64)
    answer: str | None = Field(default=None, max_length=100)  # 回答 clarify 反问

    @model_validator(mode="after")
    def need_question_or_answer(self):
        if not (self.question or "").strip() and not self.answer:
            raise ValueError("question 和 answer 至少填一个")
        return self


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def default_context() -> Context:
    from qdrant_client import AsyncQdrantClient

    from .config import get_settings
    from .db import make_engine
    from .embedding import build_embedder, register_vocabulary
    from .llm import build_llm
    from .meta import MetaRepository
    from .stores import ESValueSearch, MetaVectorStore

    s = get_settings()
    repo = MetaRepository.from_yaml(s.meta_path)
    register_vocabulary(repo.vocabulary())
    return Context(
        repo=repo,
        vstore=MetaVectorStore(AsyncQdrantClient(url=s.qdrant_url), build_embedder(s)),
        values=ESValueSearch(s.es_url),
        engine=make_engine(s.dw_url),
        llm=build_llm(s),
        settings=s,
    )


def create_app(context_factory: Callable[[], Awaitable[Context]] = default_context) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ctx = await context_factory()
        # 内存版 checkpointer：进程重启后会话丢失；多实例部署时换成 Redis / Postgres 版本
        app.state.graph = build_graph(checkpointer=InMemorySaver(), max_retries=app.state.ctx.settings.max_sql_retries)
        yield
        await app.state.ctx.engine.dispose()

    app = FastAPI(title="电商数据问数助手", lifespan=lifespan)

    async def stream(req: QueryRequest) -> AsyncIterator[str]:
        ctx, graph = app.state.ctx, app.state.graph
        config = {"configurable": {"thread_id": req.session_id}}
        payload = Command(resume=req.answer) if req.answer else {"question": req.question.strip()}
        final: dict = {}
        try:
            async for mode, chunk in graph.astream(
                payload, config=config, context=ctx, stream_mode=["custom", "values", "updates"]
            ):
                if mode == "custom":
                    yield sse(chunk.pop("type", "progress"), chunk)
                elif mode == "updates" and "__interrupt__" in chunk:
                    yield sse("clarify", {"session_id": req.session_id, **chunk["__interrupt__"][0].value})
                    return
                elif mode == "values":
                    final = chunk
        except Exception as exc:  # 节点里没兜住的异常（例如模型超时）也要告诉前端，而不是断流
            log.exception("查询失败")
            yield sse("error", {"message": f"{type(exc).__name__}: {exc}"})
            return
        if final.get("error"):
            yield sse("error", {"message": final["error"], "sql": final.get("sql"), "session_id": req.session_id})
        else:
            yield sse(
                "result",
                {"session_id": req.session_id, "question": final.get("question"), "sql": final.get("sql"), **final.get("result", {})},
            )

    @app.post("/api/query")
    async def query(req: QueryRequest):
        return StreamingResponse(
            stream(req),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # 经 Nginx 时关闭缓冲
        )

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
