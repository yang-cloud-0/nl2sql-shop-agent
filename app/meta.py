"""元数据仓库：把 meta.yaml 读成对象，供离线建库和在线召回后的"补齐主外键"使用。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ColumnMeta:
    column_id: str  # "表名.字段名"
    table: str
    name: str
    type: str
    role: str  # primary_key / foreign_key / dimension / measure
    description: str
    alias: tuple[str, ...] = ()
    ref: str | None = None  # 外键指向的 column_id
    sync_values: bool = False

    def embed_text(self) -> str:
        """写进向量库的文本：字段名 + 描述 + 别名，别名就是同义词来源。"""
        return " ".join([self.name, self.description, *self.alias])


@dataclass(frozen=True)
class MetricMeta:
    name: str
    description: str
    expression: str
    condition: str
    relevant_columns: tuple[str, ...]
    alias: tuple[str, ...] = ()

    def embed_text(self) -> str:
        return " ".join([self.name, self.description, *self.alias])


@dataclass
class TableMeta:
    name: str
    description: str
    columns: list[ColumnMeta] = field(default_factory=list)


class MetaRepository:
    def __init__(self, tables: list[TableMeta], metrics: list[MetricMeta]):
        self.tables = {t.name: t for t in tables}
        self.columns = {c.column_id: c for t in tables for c in t.columns}
        self.metrics = {m.name: m for m in metrics}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MetaRepository":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        tables = []
        for t in raw["tables"]:
            cols = [
                ColumnMeta(
                    column_id=f"{t['name']}.{c['name']}",
                    table=t["name"],
                    name=c["name"],
                    type=c["type"],
                    role=c["role"],
                    description=c["description"],
                    alias=tuple(c.get("alias", [])),
                    ref=c.get("ref"),
                    sync_values=bool(c.get("sync_values", False)),
                )
                for c in t["columns"]
            ]
            tables.append(TableMeta(t["name"], t["description"], cols))
        metrics = [
            MetricMeta(
                name=m["name"],
                description=m["description"],
                expression=m["expression"],
                condition=m.get("condition", ""),
                relevant_columns=tuple(m["relevant_columns"]),
                alias=tuple(m.get("alias", [])),
            )
            for m in raw.get("metrics", [])
        ]
        return cls(tables, metrics)

    def key_columns(self, table: str) -> list[ColumnMeta]:
        """表的主键和外键字段：裁剪表结构时无论模型选没选，都要保留，否则写不出 JOIN。"""
        return [c for c in self.tables[table].columns if c.role in ("primary_key", "foreign_key")]

    def vocabulary(self) -> set[str]:
        """所有表名、字段名、别名、指标名，用来扩充分词词典。"""
        words: set[str] = set()
        for c in self.columns.values():
            words.update([c.name, *c.alias])
        for m in self.metrics.values():
            words.update([m.name, *m.alias])
        return {w for w in words if w}
