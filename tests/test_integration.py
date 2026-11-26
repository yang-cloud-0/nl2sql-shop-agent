"""集成测试：连接 docker compose 起的真实 MySQL / Qdrant / ES。

默认跳过；先 docker compose up -d，再运行：
    INTEGRATION=1 pytest tests/test_integration.py -q
"""
import os

import pytest
from qdrant_client import AsyncQdrantClient

from app.agent.graph import build_graph
from app.agent.state import Context
from app.build import build_knowledge
from app.config import Settings
from app.db import make_engine, run_query
from app.embedding import HashEmbedder, register_vocabulary
from app.evaluation import load_cases
from app.meta import MetaRepository
from app.stores import COLUMN_COLLECTION, ESValueSearch, MetaVectorStore

from .conftest import run_graph
from .fakes import RoutingFakeLLM, script

pytestmark = pytest.mark.skipif(os.getenv("INTEGRATION") != "1", reason="需要 docker compose 起的依赖")

ADMIN = "mysql+aiomysql://root:root123@127.0.0.1:3306/shop_dw"
READONLY = "mysql+aiomysql://readonly:readonly123@127.0.0.1:3306/shop_dw"


async def test_real_stack_build_recall_and_query():
    repo = MetaRepository.from_yaml("meta/meta.yaml")
    register_vocabulary(repo.vocabulary())
    vstore = MetaVectorStore(AsyncQdrantClient(url="http://127.0.0.1:6333"), HashEmbedder(512))
    values = ESValueSearch("http://127.0.0.1:9200")
    admin, ro = make_engine(ADMIN), make_engine(READONLY)
    try:
        stats = await build_knowledge(repo, vstore, values, admin)
        assert stats["values"] > 20
        assert "dim_user.region" in [h.key for h in await vstore.search(COLUMN_COLLECTION, "大区", 5)]
        hits = await values.search("华为", 5)
        assert any(h.value == "华为" and h.column_id == "dim_product.brand" for h in hits)

        for case in load_cases():  # 40 条标准答案在 MySQL 上也能执行（只读账号）
            assert (await run_query(ro, case["gold_sql"]))["rows"], case["id"]

        llm = RoutingFakeLLM(script=script(**{"生成SQL": ["DELETE FROM fact_order"], "纠正SQL": ["SELECT 1"]}))
        ctx = Context(repo=repo, vstore=vstore, values=values, engine=ro, llm=llm, settings=Settings(_env_file=None))
        _, state = await run_graph(build_graph(), ctx, "删掉所有订单")
        assert state["blocked"]
        llm = RoutingFakeLLM(script=script(**{"生成SQL": ["SELECT u.region, COUNT(*) AS n FROM dim_user u GROUP BY u.region"]}))
        ctx.llm = llm
        _, state = await run_graph(build_graph(), ctx, "各大区用户数")
        assert state["error"] is None and state["sql"].endswith("LIMIT 200") and len(state["result"]["rows"]) == 5
    finally:
        await values.close()
        await admin.dispose()
        await ro.dispose()
