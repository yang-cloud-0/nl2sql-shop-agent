"""三路召回用到的两个存储：

- ``MetaVectorStore``：Qdrant，两个集合 column / metric，存字段与指标的向量
- ``ValueSearch``：字段取值的全文检索。生产用 Elasticsearch，测试用内存实现

为什么取值走全文检索而不是向量：用户说"华为手机"，要命中的是 product_name 里
"华为 Mate 70" 这个具体取值，这是字面匹配问题；向量检索对这类专名、型号反而容易跑偏。
"""
from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import AsyncQdrantClient, models

from .embedding import Embedder, tokenize
from .meta import ColumnMeta, MetricMeta

COLUMN_COLLECTION = "column"
METRIC_COLLECTION = "metric"
VALUE_INDEX = "column_value"


def _point_id(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


@dataclass(frozen=True)
class Hit:
    key: str  # column_id 或指标名
    score: float


class MetaVectorStore:
    def __init__(self, client: AsyncQdrantClient, embedder: Embedder):
        self.client = client
        self.embedder = embedder

    async def recreate(self) -> None:
        for name in (COLUMN_COLLECTION, METRIC_COLLECTION):
            if await self.client.collection_exists(name):
                await self.client.delete_collection(name)
            await self.client.create_collection(
                name, vectors_config=models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE)
            )

    async def upsert_columns(self, columns: list[ColumnMeta]) -> None:
        vectors = await self.embedder.embed([c.embed_text() for c in columns])
        points = [
            models.PointStruct(id=_point_id(c.column_id), vector=v, payload={"key": c.column_id, "table": c.table})
            for c, v in zip(columns, vectors)
        ]
        await self.client.upsert(COLUMN_COLLECTION, points=points)

    async def upsert_metrics(self, metrics: list[MetricMeta]) -> None:
        vectors = await self.embedder.embed([m.embed_text() for m in metrics])
        points = [models.PointStruct(id=_point_id(m.name), vector=v, payload={"key": m.name}) for m, v in zip(metrics, vectors)]
        await self.client.upsert(METRIC_COLLECTION, points=points)

    async def search(self, collection: str, query: str, k: int, threshold: float = 0.0) -> list[Hit]:
        [vector] = await self.embedder.embed([query])
        res = await self.client.query_points(collection, query=vector, limit=k, score_threshold=threshold)
        return [Hit(p.payload["key"], p.score) for p in res.points]


@dataclass(frozen=True)
class ValueHit:
    column_id: str
    value: str
    score: float


class ValueSearch(Protocol):
    async def recreate(self) -> None: ...
    async def index(self, column_id: str, values: list[str]) -> None: ...
    async def search(self, keyword: str, k: int) -> list[ValueHit]: ...
    async def exact(self, column_ids: set[str], values: set[str]) -> list[ValueHit]: ...


class ESValueSearch:
    def __init__(self, url: str):
        from elasticsearch import AsyncElasticsearch

        self.es = AsyncElasticsearch(url)

    async def recreate(self) -> None:
        await self.es.options(ignore_status=404).indices.delete(index=VALUE_INDEX)
        await self.es.indices.create(
            index=VALUE_INDEX,
            mappings={
                "properties": {
                    "column_id": {"type": "keyword"},
                    # standard 分词器对中文按单字切分，配合 minimum_should_match 做模糊匹配；
                    # 生产环境建议换 IK 分词插件
                    "value": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                }
            },
        )

    async def index(self, column_id: str, values: list[str]) -> None:
        from elasticsearch.helpers import async_bulk

        actions = (
            {"_index": VALUE_INDEX, "_id": hashlib.md5(f"{column_id}:{v}".encode()).hexdigest(), "column_id": column_id, "value": v}
            for v in values
        )
        await async_bulk(self.es, actions, refresh=True)

    async def search(self, keyword: str, k: int) -> list[ValueHit]:
        resp = await self.es.search(
            index=VALUE_INDEX,
            size=k,
            query={"match": {"value": {"query": keyword, "minimum_should_match": "75%"}}},
        )
        return [ValueHit(h["_source"]["column_id"], h["_source"]["value"], h["_score"]) for h in resp["hits"]["hits"]]

    async def exact(self, column_ids: set[str], values: set[str]) -> list[ValueHit]:
        if not column_ids or not values:
            return []
        resp = await self.es.search(
            index=VALUE_INDEX,
            size=min(len(column_ids) * len(values), 2000),
            query={"bool": {"filter": [
                {"terms": {"column_id": sorted(column_ids)}},
                {"terms": {"value.raw": sorted(values)}},
            ]}},
        )
        return [ValueHit(h["_source"]["column_id"], h["_source"]["value"], 1.0) for h in resp["hits"]["hits"]]

    async def close(self) -> None:
        await self.es.close()


class InMemoryValueSearch:
    """测试 / 无 ES 时使用：按 token 重合比例打分，阈值与 ES 的 75% 接近。"""

    def __init__(self):
        self.docs: list[tuple[str, str, set[str]]] = []

    async def recreate(self) -> None:
        self.docs.clear()

    async def index(self, column_id: str, values: list[str]) -> None:
        self.docs += [(column_id, v, set(tokenize(v))) for v in values]

    async def search(self, keyword: str, k: int) -> list[ValueHit]:
        q = set(tokenize(keyword))
        if not q:
            return []
        scored = []
        for column_id, value, toks in self.docs:
            overlap = len(q & toks) / len(q)
            if overlap >= 0.75:
                scored.append(ValueHit(column_id, value, overlap))
        scored.sort(key=lambda h: -h.score)
        return scored[:k]

    async def exact(self, column_ids: set[str], values: set[str]) -> list[ValueHit]:
        return [ValueHit(column, value, 1.0) for column, value, _ in self.docs
                if column in column_ids and value in values]
