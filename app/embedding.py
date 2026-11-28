"""Embedding 封装。

- ``OpenAICompatEmbedder``：配置了 EMBEDDING_API_KEY 时使用（通义 text-embedding-v3、bge 等兼容端点）
- ``HashEmbedder``：没有密钥时的本地兜底。分词 + 字二元组哈希到固定维度，
  本质是"词袋相似度"，只能匹配字面重合的词，**没有语义能力**，仅保证离线能跑通和测试稳定。
"""
from __future__ import annotations

import hashlib
import logging
import math
from typing import Protocol

import jieba

jieba.setLogLevel(logging.WARNING)


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def tokenize(text: str) -> list[str]:
    text = text.lower()
    words = [w.strip() for w in jieba.lcut_for_search(text) if w.strip()]
    chars = [c for c in text if not c.isspace()]
    bigrams = ["".join(chars[i : i + 2]) for i in range(len(chars) - 1)]
    return words + bigrams


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]


class OpenAICompatEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str, dim: int, batch_size: int = 10):
        from langchain_openai import OpenAIEmbeddings

        self.dim = dim
        # 百炼 text-embedding-v3 每次请求最多 10 条，langchain 默认一批 1000 条会直接 400。
        # 这里自己分批，不同服务商的上限不同，可以用 EMBEDDING_BATCH_SIZE 调整。
        self.batch_size = max(1, batch_size)
        self._client = OpenAIEmbeddings(
            base_url=base_url, api_key=api_key, model=model, dimensions=dim,
            check_embedding_ctx_length=False, chunk_size=self.batch_size,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(await self._client.aembed_documents(texts[i:i + self.batch_size]))
        return out


def build_embedder(settings) -> Embedder:
    if settings.embedding_api_key:
        return OpenAICompatEmbedder(
            settings.embedding_base_url, settings.embedding_api_key, settings.embedding_model, settings.embedding_dim,
            settings.embedding_batch_size,
        )
    return HashEmbedder(settings.embedding_dim)


def register_vocabulary(words: set[str]) -> None:
    """把业务词加进 jieba 词典，避免"客单价"被切成"客 / 单价"。"""
    for w in words:
        jieba.add_word(w, freq=2000)
