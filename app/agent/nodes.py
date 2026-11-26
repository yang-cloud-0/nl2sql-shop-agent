"""状态图的各个节点。每个节点：读 State → 做一件事 → 返回要更新的字段，并上报进度。"""
from __future__ import annotations

import jieba.analyse
from langgraph.runtime import Runtime

from ..llm import ask_json
from . import prompts
from .progress import emit
from .state import Context, QueryState


async def extract_keywords(state: QueryState, runtime: Runtime[Context]) -> dict:
    step = "extract_keywords"
    emit(step, "running")
    question = state["question"]
    words = [w for w in jieba.analyse.extract_tags(question, topK=8) if len(w) >= 2 or w.isalpha()]
    try:
        expanded = await ask_json(runtime.context.llm, prompts.EXPAND_KEYWORDS.format(question=question))
        words += [str(w) for w in expanded if isinstance(w, str)]
    except Exception as exc:  # 扩展失败不影响主流程，只用分词结果
        emit(step, "running", f"同义扩展失败，仅使用分词结果：{exc}")
    # 去重并保持顺序；整句也作为一个检索词，向量检索对整句的效果通常更好
    keywords = list(dict.fromkeys([question, *words]))
    emit(step, "success", "、".join(keywords[1:]))
    return {"keywords": keywords}


# ---------------- 三路并行召回 ----------------
# 三个节点都从 extract_keywords 出发、并行执行，最后在 merge_retrieved 汇合。
# 各自写不同的 State 字段（column_hits / metric_hits / value_hits），所以不需要 reducer。


async def _vector_recall(runtime: Runtime[Context], collection: str, keywords: list[str], k: int) -> list[str]:
    seen: dict[str, float] = {}
    for kw in keywords:
        for hit in await runtime.context.vstore.search(collection, kw, k, threshold=0.1):
            seen[hit.key] = max(seen.get(hit.key, 0.0), hit.score)
    return [key for key, _ in sorted(seen.items(), key=lambda kv: -kv[1])]


async def recall_column(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("recall_column", "running")
    from ..stores import COLUMN_COLLECTION

    hits = await _vector_recall(runtime, COLUMN_COLLECTION, state["keywords"], runtime.context.settings.column_top_k)
    emit("recall_column", "success", f"{len(hits)} 个字段")
    return {"column_hits": hits}


async def recall_metric(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("recall_metric", "running")
    from ..stores import METRIC_COLLECTION

    hits = await _vector_recall(runtime, METRIC_COLLECTION, state["keywords"], runtime.context.settings.metric_top_k)
    emit("recall_metric", "success", "、".join(hits) or "无")
    return {"metric_hits": hits}


async def recall_value(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("recall_value", "running")
    found: dict[tuple[str, str], float] = {}
    for kw in state["keywords"][1:]:  # 整句太长，不适合做取值匹配，只用拆出来的词
        for h in await runtime.context.values.search(kw, runtime.context.settings.value_top_k):
            key = (h.column_id, h.value)
            found[key] = max(found.get(key, 0.0), h.score)
    hits = [{"column_id": c, "value": v} for (c, v), _ in sorted(found.items(), key=lambda kv: -kv[1])]
    emit("recall_value", "success", "、".join(h["value"] for h in hits) or "无")
    return {"value_hits": hits}


async def merge_retrieved(state: QueryState, runtime: Runtime[Context]) -> dict:
    """汇合三路结果：按 column_id 去重，按表分组，并补齐每张表的主外键。"""
    emit("merge_retrieved", "running")
    repo = runtime.context.repo
    column_ids: list[str] = list(state.get("column_hits", []))
    for name in state.get("metric_hits", []):
        column_ids += repo.metrics[name].relevant_columns  # 指标依赖的字段也要带上
    values_by_col: dict[str, list[str]] = {}
    for h in state.get("value_hits", []):
        column_ids.append(h["column_id"])
        values_by_col.setdefault(h["column_id"], []).append(h["value"])

    column_ids = [c for c in dict.fromkeys(column_ids) if c in repo.columns]  # 去重，并丢掉已不存在的旧索引数据
    tables = list(dict.fromkeys(repo.columns[c].table for c in column_ids))
    for t in tables:
        column_ids += [k.column_id for k in repo.key_columns(t) if k.column_id not in column_ids]

    table_infos = []
    for t in tables:
        cols = [repo.columns[c] for c in column_ids if repo.columns[c].table == t]
        table_infos.append(
            {
                "name": t,
                "description": repo.tables[t].description,
                "columns": [
                    {
                        "column_id": c.column_id,
                        "name": c.name,
                        "type": c.type,
                        "role": c.role,
                        "ref": c.ref,
                        "description": c.description,
                        "values": values_by_col.get(c.column_id, []),
                    }
                    for c in cols
                ],
            }
        )
    metric_infos = [
        {
            "name": m.name,
            "description": m.description,
            "expression": m.expression,
            "condition": m.condition,
        }
        for m in (repo.metrics[n] for n in state.get("metric_hits", []))
    ]
    emit("merge_retrieved", "success", f"{len(tables)} 张表、{len(column_ids)} 个字段")
    return {"table_infos": table_infos, "metric_infos": metric_infos}


# ---------------- 过滤：模型只做选择，程序做裁剪 ----------------


def _tables_yaml(table_infos: list[dict]) -> str:
    import yaml

    view = [
        {
            "表": t["name"],
            "说明": t["description"],
            "字段": [
                {"名": c["name"], "类型": c["type"], "说明": c["description"], **({"示例取值": c["values"]} if c["values"] else {})}
                for c in t["columns"]
            ],
        }
        for t in table_infos
    ]
    return yaml.safe_dump(view, allow_unicode=True, sort_keys=False)


def prune_tables(table_infos: list[dict], selection: dict) -> list[dict]:
    """按模型的选择裁剪表结构。

    - 模型选了不存在的表 / 字段：直接忽略（防止编造字段进入提示词）
    - 主外键永远保留：模型常常漏选它们，导致后面写不出 JOIN
    - 模型一个合法选择都没有：退回全部候选，宁可上下文多一点也不能空
    """
    if not isinstance(selection, dict):
        return table_infos
    kept = []
    for t in table_infos:
        chosen = selection.get(t["name"])
        if not isinstance(chosen, list):
            continue
        chosen_set = {str(c) for c in chosen}
        cols = [c for c in t["columns"] if c["name"] in chosen_set or c["role"] in ("primary_key", "foreign_key")]
        if any(c["name"] in chosen_set for c in cols):
            kept.append({**t, "columns": cols})
    return kept or table_infos


async def filter_table(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("filter_table", "running")
    tables = state.get("table_infos", [])
    try:
        selection = await ask_json(
            runtime.context.llm, prompts.FILTER_TABLE.format(question=state["question"], tables=_tables_yaml(tables))
        )
    except Exception as exc:
        emit("filter_table", "running", f"筛选失败，保留全部候选：{exc}")
        selection = {}
    kept = prune_tables(tables, selection)
    emit("filter_table", "success", "、".join(f"{t['name']}({len(t['columns'])})" for t in kept))
    return {"table_infos": kept}


async def filter_metric(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("filter_metric", "running")
    metrics = state.get("metric_infos", [])
    if not metrics:
        emit("filter_metric", "success", "无候选指标")
        return {"metric_infos": []}
    listing = "\n".join(f"- {m['name']}：{m['description']}" for m in metrics)
    try:
        chosen = await ask_json(runtime.context.llm, prompts.FILTER_METRIC.format(question=state["question"], metrics=listing))
        names = {str(n) for n in chosen} if isinstance(chosen, list) else set()
    except Exception:
        names = {m["name"] for m in metrics}
    kept = [m for m in metrics if m["name"] in names]  # 只保留候选里真实存在的指标
    emit("filter_metric", "success", "、".join(m["name"] for m in kept) or "无")
    return {"metric_infos": kept}
