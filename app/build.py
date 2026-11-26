"""离线建库：把 meta.yaml 和业务库里的取值写进 Qdrant / ES。

在线链路只读这些索引，不再扫业务库，所以每次元数据或维度取值变化后要重跑一次。
"""
from __future__ import annotations

import logging

from sqlalchemy.ext.asyncio import AsyncEngine

from .db import fetch_distinct
from .meta import MetaRepository
from .stores import MetaVectorStore, ValueSearch

log = logging.getLogger(__name__)


async def build_knowledge(repo: MetaRepository, vstore: MetaVectorStore, values: ValueSearch, engine: AsyncEngine) -> dict:
    await vstore.recreate()
    await vstore.upsert_columns(list(repo.columns.values()))
    await vstore.upsert_metrics(list(repo.metrics.values()))
    await values.recreate()
    value_count = 0
    for col in repo.columns.values():
        if not col.sync_values:
            continue
        distinct = await fetch_distinct(engine, col.table, col.name)
        await values.index(col.column_id, distinct)
        value_count += len(distinct)
        log.info("同步取值 %s：%d 个", col.column_id, len(distinct))
    stats = {"columns": len(repo.columns), "metrics": len(repo.metrics), "values": value_count}
    log.info("建库完成 %s", stats)
    return stats
