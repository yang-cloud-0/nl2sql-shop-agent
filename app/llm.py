"""大模型封装：任意 OpenAI 兼容端点；统一处理"让模型返回 JSON"。"""
from __future__ import annotations

import json
import re

from langchain_core.language_models import BaseChatModel


def build_llm(settings) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    if not settings.llm_api_key:
        raise RuntimeError("没有配置 LLM_API_KEY，请在 .env 中填写 OpenAI 兼容端点的密钥")
    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        temperature=0,
        timeout=settings.llm_timeout,
        max_retries=1,
    )


_FENCE = re.compile(r"```(?:json|sql)?\s*(.*?)```", re.S)


def strip_fence(text: str) -> str:
    m = _FENCE.search(text)
    return (m.group(1) if m else text).strip()


async def ask_text(llm: BaseChatModel, prompt: str) -> str:
    msg = await llm.ainvoke(prompt)
    return strip_fence(str(msg.content))


async def ask_json(llm: BaseChatModel, prompt: str):
    """模型偶尔会在 JSON 外面包一层 ```json``` 或多说一句话，这里只取第一个 JSON 片段。"""
    text = await ask_text(llm, prompt)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError(f"模型没有返回 JSON：{text[:200]}")
    return json.loads(text[start : text.rfind("]" if text[start] == "[" else "}") + 1])
