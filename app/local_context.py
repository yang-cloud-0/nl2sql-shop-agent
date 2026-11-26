"""本地模式：不依赖 Docker，用 SQLite + Qdrant 内存模式 + 内存版取值检索。

适合在没有装 MySQL / Qdrant / ES 的电脑上跑评测或体验，大模型和 Embedding 仍用 .env 里的真实配置。
数据与 MySQL 初始化脚本是同一份（app/sample_db.py），所以评测结果可比。
"""
from __future__ import annotations

from qdrant_client import AsyncQdrantClient
from sqlalchemy import text

from .agent.state import Context
from .build import build_knowledge
from .config import get_settings
from .db import make_engine
from .embedding import build_embedder, register_vocabulary
from .llm import build_llm
from .meta import MetaRepository
from .sample_db import DDL, generate, insert_statements
from .stores import InMemoryValueSearch, MetaVectorStore


async def local_context() -> Context:
    s = get_settings()
    engine = make_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        for stmt in DDL + insert_statements(generate()):
            await conn.execute(text(stmt))
    repo = MetaRepository.from_yaml(s.meta_path)
    register_vocabulary(repo.vocabulary())
    vstore = MetaVectorStore(AsyncQdrantClient(location=":memory:"), build_embedder(s))
    values = InMemoryValueSearch()
    await build_knowledge(repo, vstore, values, engine)
    return Context(repo=repo, vstore=vstore, values=values, engine=engine, llm=build_llm(s), settings=s)
