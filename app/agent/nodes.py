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
