import asyncio

from app.embedding import OpenAICompatEmbedder


class FakeClient:
    def __init__(self):
        self.calls = []

    async def aembed_documents(self, texts):
        self.calls.append(len(texts))
        return [[float(len(t))] for t in texts]


def test_embed_splits_into_batches_and_keeps_order():
    e = OpenAICompatEmbedder("http://x/v1", "k", "m", 1, batch_size=10)
    e._client = FakeClient()
    texts = ["a" * i for i in range(1, 24)]
    vecs = asyncio.run(e.embed(texts))
    assert e._client.calls == [10, 10, 3]  # 百炼单次最多 10 条
    assert vecs == [[float(i)] for i in range(1, 24)]
