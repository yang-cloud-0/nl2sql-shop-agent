"""业务库访问。生产是 MySQL（aiomysql），测试是 SQLite（aiosqlite），接口一致。"""
from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine


def make_engine(url: str, max_execution_ms: int = 5000) -> AsyncEngine:
    kwargs = {}
    if url.startswith("mysql"):
        # 单条查询最多执行 5 秒，防止大表全表扫描拖垮业务库（仅对 SELECT 生效）
        kwargs["connect_args"] = {"init_command": f"SET SESSION MAX_EXECUTION_TIME={int(max_execution_ms)}"}
        return create_async_engine(url, pool_pre_ping=True, pool_recycle=1800, **kwargs)
    return create_async_engine(url)


async def fetch_distinct(engine: AsyncEngine, table: str, column: str, limit: int = 1000) -> list[str]:
    # 表名、字段名来自 meta.yaml（受信任的配置），不是用户输入
    sql = f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL LIMIT {int(limit)}"
    async with engine.connect() as conn:
        rows = (await conn.execute(text(sql))).all()
    return [str(r[0]) for r in rows]


async def explain(engine: AsyncEngine, sql: str) -> None:
    """EXPLAIN 预检：不真正执行，只让数据库做语法和字段解析，出错抛异常。"""
    async with engine.connect() as conn:
        await conn.execute(text(f"EXPLAIN {sql}"))


async def run_query(engine: AsyncEngine, sql: str) -> dict[str, Any]:
    async with engine.connect() as conn:
        result = await conn.execute(text(sql))
        columns = list(result.keys())
        rows = [[_jsonable(v) for v in r] for r in result.all()]
    return {"columns": columns, "rows": rows}


def _jsonable(v):
    if v is None or isinstance(v, (int, float, str, bool)):
        return v
    return str(v)  # Decimal / date 转字符串，方便 JSON 序列化
