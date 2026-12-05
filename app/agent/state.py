"""图的状态（State）与运行时依赖（Context）。

State 只放"这一次查询过程中产生的数据"，可以被 checkpointer 序列化保存；
Context 放客户端、连接池这类不可序列化的依赖，通过 LangGraph Runtime 注入每个节点。
"""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from sqlalchemy.ext.asyncio import AsyncEngine

from ..config import Settings
from ..meta import MetaRepository
from ..stores import MetaVectorStore, ValueSearch


class QueryState(TypedDict, total=False):
    question: str  # 本轮实际用于检索和生成的问题（追问会被改写成完整问题）
    raw_question: str  # 用户原话
    # 多轮历史：operator.add 作为 reducer，每轮追加一条，靠 checkpointer 按会话保存
    history: Annotated[list[dict], operator.add]
    keywords: list[str]
    # 三路召回各写各的字段，并行时不会互相覆盖
    column_hits: list[str]
    metric_hits: list[str]
    value_hits: list[dict]
    product_scope: dict[str, str]  # 本轮题干明确写出的品牌和品类
    # 汇合 + 过滤之后给 SQL 生成用的上下文
    table_infos: list[dict]
    metric_infos: list[dict]
    extra_context: dict
    sql: str
    error: str | None
    retries: int  # 已经纠错的次数，校验回边靠它限制上限
    blocked: bool  # 触发只读防护：不进纠错循环，直接拒绝
    metric_issue: bool  # 最近一次校验失败是因为漏了指标口径条件
    result: dict[str, Any]
    # 故障注入评测专用：第一条 SQL 被改坏时记录故障类型和改坏前的 SQL，线上不会写这两个字段
    injected_fault: str | None
    clean_sql: str | None


@dataclass
class Context:
    repo: MetaRepository
    vstore: MetaVectorStore
    values: ValueSearch
    engine: AsyncEngine
    llm: BaseChatModel
    settings: Settings
