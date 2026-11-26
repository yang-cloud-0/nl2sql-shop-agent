import pytest_asyncio
from qdrant_client import AsyncQdrantClient
from sqlalchemy import text

from app.build import build_knowledge
from app.db import make_engine
from app.embedding import HashEmbedder, register_vocabulary
from app.meta import MetaRepository
from app.sample_db import DDL, generate, insert_statements
from app.stores import InMemoryValueSearch, MetaVectorStore


@pytest_asyncio.fixture
async def engine():
    eng = make_engine("sqlite+aiosqlite:///:memory:")
    async with eng.begin() as conn:
        for stmt in DDL + insert_statements(generate()):
            await conn.execute(text(stmt))
    yield eng
    await eng.dispose()


@pytest_asyncio.fixture
async def knowledge(engine):
    repo = MetaRepository.from_yaml("meta/meta.yaml")
    register_vocabulary(repo.vocabulary())
    vstore = MetaVectorStore(AsyncQdrantClient(location=":memory:"), HashEmbedder(256))
    values = InMemoryValueSearch()
    stats = await build_knowledge(repo, vstore, values, engine)
    return repo, vstore, values, stats


def make_context(knowledge, engine, llm):
    from app.agent.state import Context
    from app.config import Settings

    repo, vstore, values, _ = knowledge
    return Context(repo=repo, vstore=vstore, values=values, engine=engine, llm=llm, settings=Settings(_env_file=None))


async def run_graph(graph, ctx, question, config=None):
    """跑一遍图，返回 (进度事件列表, 最终 state)。"""
    events = []
    final = None
    async for mode, chunk in graph.astream({"question": question}, config=config, context=ctx, stream_mode=["custom", "values"]):
        if mode == "custom":
            events.append(chunk)
        else:
            final = chunk
    return events, final
