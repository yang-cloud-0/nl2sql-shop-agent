"""离线建库入口：python -m scripts.build_meta

需要 MySQL / Qdrant / ES 已启动（docker compose up -d）。
建库读取取值用的是 root 账号（DW_ADMIN_URL），在线查询用只读账号（DW_URL）。
"""
import asyncio
import logging
import os

from qdrant_client import AsyncQdrantClient

from app.build import build_knowledge
from app.config import get_settings
from app.db import make_engine
from app.embedding import build_embedder, register_vocabulary
from app.meta import MetaRepository
from app.stores import ESValueSearch, MetaVectorStore


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = get_settings()
    repo = MetaRepository.from_yaml(s.meta_path)
    register_vocabulary(repo.vocabulary())
    engine = make_engine(os.getenv("DW_ADMIN_URL", s.dw_url))
    values = ESValueSearch(s.es_url)
    try:
        stats = await build_knowledge(repo, MetaVectorStore(AsyncQdrantClient(url=s.qdrant_url), build_embedder(s)), values, engine)
        print(stats)
    finally:
        await values.close()
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
