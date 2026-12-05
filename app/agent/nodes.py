"""状态图的各个节点。每个节点：读 State → 做一件事 → 返回要更新的字段，并上报进度。"""
from __future__ import annotations

import jieba.analyse
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from ..db import explain, run_query
from ..llm import ask_json, ask_text
from . import prompts
from .guard import UnsafeSQLError, enforce_readonly
from .metric_check import missing_conditions, missing_product_filters
from .metric_intent import (
    all_order_states,
    catalog_only,
    explicit_order_count,
    explicit_order_scope,
    mentions_metric,
    purchaser_count_only,
)
from .product_scope import BRAND_COLUMN, CATEGORY_COLUMN, recall_product_scope
from .progress import emit
from .result_shape import directly_counts_order_rows, result_shape_notes
from .state import Context, QueryState
from .value_check import missing_status_filter, unknown_values


async def rewrite_question(state: QueryState, runtime: Runtime[Context]) -> dict:
    """多轮追问：有历史时，把"那华南呢"改写成"华南大区上个月的 GMV 是多少"。"""
    raw = state["question"]
    history = state.get("history", [])[-3:]  # 只带最近 3 轮，控制 token
    if not history:
        return {"raw_question": raw}
    emit("rewrite_question", "running")
    lines = "\n".join(f"第{i + 1}轮 用户：{h['question']}\n第{i + 1}轮 SQL：{h['sql']}" for i, h in enumerate(history))
    try:
        rewritten = await ask_text(runtime.context.llm, prompts.REWRITE_QUESTION.format(history=lines, question=raw))
    except Exception as exc:
        emit("rewrite_question", "error", f"改写失败，按原问题处理：{exc}")
        return {"raw_question": raw}
    rewritten = rewritten.strip() or raw
    emit("rewrite_question", "success", rewritten)
    return {"raw_question": raw, "question": rewritten}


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
    # 每个新问题都从 0 开始计纠错次数
    return {"keywords": keywords, "retries": 0, "error": None, "blocked": False}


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
    explicit = explicit_order_count(state["question"], runtime.context.repo)
    if explicit and explicit.name not in hits:
        hits.insert(0, explicit.name)
    emit("recall_metric", "success", "、".join(hits) or "无")
    return {"metric_hits": hits}


async def recall_value(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("recall_value", "running")
    found: dict[tuple[str, str], float] = {}
    for kw in state["keywords"][1:]:  # 整句太长，不适合做取值匹配，只用拆出来的词
        for h in await runtime.context.values.search(kw, runtime.context.settings.value_top_k):
            key = (h.column_id, h.value)
            found[key] = max(found.get(key, 0.0), h.score)
    product_scope = await recall_product_scope(state["question"], runtime.context.values)
    if product_scope:
        found[(BRAND_COLUMN, product_scope["brand"])] = 1.0
        found[(CATEGORY_COLUMN, product_scope["category"])] = 1.0
    hits = [{"column_id": c, "value": v} for (c, v), _ in sorted(found.items(), key=lambda kv: -kv[1])]
    emit("recall_value", "success", "、".join(h["value"] for h in hits) or "无")
    return {"value_hits": hits, "product_scope": product_scope}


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
    explicit = explicit_order_count(state["question"], runtime.context.repo)
    required_columns = list(explicit.relevant_columns) if explicit else []
    if state.get("product_scope"):
        required_columns.extend((BRAND_COLUMN, CATEGORY_COLUMN))
    if required_columns:
        required = {t["name"]: [c["name"] for c in t["columns"]] for t in kept}
        for column_id in required_columns:
            column = runtime.context.repo.columns[column_id]
            required.setdefault(column.table, []).append(column.name)
        kept = prune_tables(tables, required)
    emit("filter_table", "success", "、".join(f"{t['name']}({len(t['columns'])})" for t in kept))
    return {"table_infos": kept}


async def filter_metric(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("filter_metric", "running")
    question = state["question"]
    repo = runtime.context.repo
    metrics = state.get("metric_infos", [])
    by_name = {m["name"]: m for m in metrics}
    order_count = explicit_order_count(question, repo)
    other_mentioned = any(m != order_count and mentions_metric(question, m) for m in repo.metrics.values())
    if catalog_only(question, repo):
        emit("filter_metric", "success", "商品目录，未应用订单指标")
        return {"metric_infos": []}
    if purchaser_count_only(question, repo):
        emit("filter_metric", "success", "统计去重用户，未应用订单指标")
        return {"metric_infos": []}
    if all_order_states(question):
        # 用户给出了范围，只保留题干明确要求的指标，避免套用默认的支付口径。
        by_name = {name: info for name, info in by_name.items() if mentions_metric(question, repo.metrics[name])}
    if order_count:
        info = by_name[order_count.name]
        if explicit_order_scope(question):
            info = {**info, "condition": "", "description": "按用户指定的订单状态范围统计订单数"}
        by_name[order_count.name] = info
        if not other_mentioned:
            emit("filter_metric", "success", order_count.name)
            return {"metric_infos": [info]}
    if not by_name:
        emit("filter_metric", "success", "无适用指标")
        return {"metric_infos": []}
    if all_order_states(question):
        by_name = {
            name: {**info, "condition": "", "description": "按用户指定的订单状态范围计算"}
            if info["condition"].startswith("fact_order.status =") else info
            for name, info in by_name.items()
        }
    listing = "\n".join(f"- {m['name']}：{m['description']}" for m in by_name.values())
    try:
        reply = await ask_json(runtime.context.llm, prompts.FILTER_METRIC.format(question=question, metrics=listing))
    except Exception:
        reply = {}
    if isinstance(reply, list):  # 兼容模型只回了数组
        reply = {"selected": reply}
    if not isinstance(reply, dict):
        reply = {}
    selection = reply.get("selected")
    names = [n for n in selection if isinstance(n, str) and n in by_name] if isinstance(selection, list) else []

    clarify = reply.get("clarify")
    if isinstance(clarify, dict):
        offered = clarify.get("options")
        options = list(dict.fromkeys(o for o in offered if isinstance(o, str) and o in by_name
                                     and (not order_count or o != order_count.name))) if isinstance(offered, list) else []
        if len(options) >= 2:
            # 口径有歧义：暂停整张图，把问题抛给用户。
            # interrupt 的返回值就是用户通过 Command(resume=...) 传回来的选择；
            # 暂停期间状态保存在 checkpointer 里，恢复后从这个节点重新执行。
            emit("filter_metric", "running", "口径有歧义，等待用户确认")
            choice = interrupt({"question": clarify.get("question") or "请选择统计口径", "options": options})
            names = [choice] if choice in by_name else options[:1]
    if order_count:
        names.insert(0, order_count.name)
    kept = [by_name[n] for n in dict.fromkeys(names)]
    emit("filter_metric", "success", "、".join(m["name"] for m in kept) or "无")
    return {"metric_infos": kept}


# ---------------- 生成、校验、执行 ----------------


def _metrics_text(metric_infos: list[dict]) -> str:
    if not metric_infos:
        return "（无）"
    return "\n".join(
        f"- {m['name']} = {m['expression']}" + (f"，过滤条件：{m['condition']}" if m["condition"] else "") + f"（{m['description']}）"
        for m in metric_infos
    )


def _question_scope(state: QueryState, runtime: Runtime[Context]) -> str:
    question = state["question"]
    repo = runtime.context.repo
    notes = result_shape_notes(question)
    if scope := state.get("product_scope"):
        notes.append(f"商品范围同时要求品牌 {scope['brand']!r} 和品类 {scope['category']!r}，请在 dim_product 上分别使用等值条件。")
    if purchaser_count_only(question, repo):
        notes.append("统计的是买过或下过单的独立用户。同一用户有多笔订单只计一次，使用 COUNT(DISTINCT fact_order.user_id) 或先按用户去重再计数。")
        if "成功购买" in question or "购买成功" in question:
            notes.append("成功购买对应 status = '已支付'，用户明确指定状态范围时按用户要求。")
    if all_order_states(question):
        notes.append("本题覆盖所有订单状态。除非用户明确要求按状态分组或计算某个状态的指标，否则不要按订单状态过滤。")
    if catalog_only(question, repo):
        notes.append("本题只查商品目录，使用 dim_product，无须连接订单表。用户只问有哪些商品时，只返回商品名称。")
    return "\n" + "\n".join(notes) if notes else ""


async def add_extra_context(state: QueryState, runtime: Runtime[Context]) -> dict:
    """补充模型自己不知道的信息：今天几号（"上个月"要靠它）、数据库方言和版本。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from sqlalchemy import text

    emit("add_extra_context", "running")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    engine = runtime.context.engine
    dialect = engine.dialect.name
    version = ""
    try:
        async with engine.connect() as conn:
            q = "SELECT sqlite_version()" if dialect == "sqlite" else "SELECT VERSION()"
            version = str((await conn.execute(text(q))).scalar())
    except Exception:
        pass
    ctx = {
        "today": now.strftime("%Y-%m-%d"),
        "weekday": "星期" + "一二三四五六日"[now.weekday()],
        "dialect": {"mysql": "MySQL", "sqlite": "SQLite"}.get(dialect, dialect),
        "version": version,
    }
    emit("add_extra_context", "success", f"{ctx['today']} · {ctx['dialect']} {version}")
    return {"extra_context": ctx}


async def generate_sql(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("generate_sql", "running")
    ec = state["extra_context"]
    prompt = prompts.GENERATE_SQL.format(
        question=state["question"],
        tables=_tables_yaml(state["table_infos"]),
        metrics=_metrics_text(state.get("metric_infos", [])),
        **ec,
    )
    sql = (await ask_text(runtime.context.llm, prompt + _question_scope(state, runtime))).rstrip(";").strip()
    emit("generate_sql", "success", sql)
    return {"sql": sql}


async def validate_sql(state: QueryState, runtime: Runtime[Context]) -> dict:
    """两步：先只读防护（程序规则），再 EXPLAIN 预检（数据库解析）。"""
    emit("validate_sql", "running")
    ctx = runtime.context
    dialect = {"mysql": "mysql", "sqlite": "sqlite"}.get(ctx.engine.dialect.name, "mysql")
    try:
        # 只有 MySQL 的本库名可以作为表名前缀，其他库（mysql、information_schema 等）一律拒绝
        schemas = {ctx.engine.url.database} if dialect == "mysql" and ctx.engine.url.database else set()
        safe_sql = enforce_readonly(state["sql"], dialect, set(ctx.repo.tables), ctx.settings.default_limit,
                                    allowed_schemas=schemas,
                                    correct_unknown_tables=ctx.settings.correct_unknown_tables)
    except UnsafeSQLError as exc:
        emit("validate_sql", "error", f"已拦截：{exc}")
        return {"error": f"已拦截不安全的 SQL：{exc}", "blocked": True}
    except ValueError as exc:  # 语法错误，交给纠错
        safe_sql, parse_error = state["sql"], exc
    else:
        parse_error = None
    try:
        if parse_error:
            raise parse_error
        await explain(ctx.engine, safe_sql)
    except Exception as exc:
        # 失败分支必须上报 error：之前这里写成了 success，前端会显示"校验通过"，
        # 但实际进入了纠错分支，用户看到的进度和真实执行路径对不上
        msg = _short_error(exc)
        retries, limit = state.get("retries", 0), runtime.context.settings.max_sql_retries
        if retries >= limit:
            msg = f"已纠错 {retries} 次仍未通过校验：{msg}"
        emit("validate_sql", "error", msg)
        return {"error": msg}
    if missing := missing_product_filters(safe_sql, state.get("product_scope", {}), dialect):
        msg = "SQL 没有准确保留题目指定的商品范围：" + "、".join(missing)
        emit("validate_sql", "error", msg)
        return {"error": msg, "metric_issue": False}
    # 取值和订单状态：SQL 能跑但查的值不存在，结果是 0 或空，数据库和 EXPLAIN 都不会报错
    if ctx.settings.check_values:
        problems = await unknown_values(safe_sql, dialect, ctx.repo, ctx.values, state["question"])
        if status_issue := missing_status_filter(safe_sql, state["question"], dialect):
            problems.append(status_issue)
        if problems:
            msg = "；".join(problems)
            emit("validate_sql", "error", msg)
            return {"error": msg, "metric_issue": False}
    if purchaser_count_only(state["question"], ctx.repo) and directly_counts_order_rows(safe_sql, dialect):
        msg = "问题统计独立用户，但 SQL 直接对订单行或订单 ID 计数。请按 user_id 去重后计数。"
        emit("validate_sql", "error", msg)
        return {"error": msg, "metric_issue": False}
    # 第三步：指标口径检查。前两步只能发现“SQL 写不对”，发现不了“SQL 能跑但口径算错”
    if ctx.settings.check_metric_conditions:
        problems = missing_conditions(safe_sql, state.get("metric_infos", []), dialect)
        if problems:
            msg = "；".join(problems)
            retries, limit = state.get("retries", 0), ctx.settings.max_sql_retries
            if retries >= limit:
                msg = f"已纠错 {retries} 次仍未通过校验：{msg}"
            emit("validate_sql", "error", msg)
            return {"error": msg, "metric_issue": True}
    emit("validate_sql", "success")
    return {"error": None, "sql": safe_sql, "metric_issue": False}  # 执行的是补过 LIMIT 的版本


async def correct_sql(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("correct_sql", "running", state.get("error"))
    prompt = prompts.CORRECT_SQL.format(
        question=state["question"],
        tables=_tables_yaml(state["table_infos"]),
        metrics=_metrics_text(state.get("metric_infos", [])),
        sql=state["sql"],
        error=state["error"],
        dialect=state["extra_context"]["dialect"],
    )
    sql = (await ask_text(runtime.context.llm, prompt + _question_scope(state, runtime))).rstrip(";").strip()
    retries = state.get("retries", 0) + 1
    emit("correct_sql", "success", f"第 {retries} 次纠错：{sql}")
    return {"sql": sql, "retries": retries}


async def run_sql(state: QueryState, runtime: Runtime[Context]) -> dict:
    emit("run_sql", "running")
    try:
        result = await run_query(runtime.context.engine, state["sql"])
    except Exception as exc:
        emit("run_sql", "error", _short_error(exc))
        return {"error": _short_error(exc), "result": {}}
    emit("run_sql", "success", f"{len(result['rows'])} 行")
    # 只有成功的轮次写入历史，追问改写时才有可靠的上一轮 SQL 可参考
    turn = {"question": state["question"], "sql": state["sql"]}
    return {"error": None, "result": result, "history": [turn]}


def _short_error(exc: Exception) -> str:
    """数据库异常里常带整条 SQL 和堆栈，只留第一行，既省 token 又不泄露连接信息。"""
    msg = str(getattr(exc, "orig", None) or exc)
    return msg.splitlines()[0][:300]
