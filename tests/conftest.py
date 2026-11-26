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
