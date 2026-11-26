from app.stores import COLUMN_COLLECTION, METRIC_COLLECTION


async def test_offline_build_and_basic_recall(knowledge):
    repo, vstore, values, stats = knowledge
    assert stats["columns"] == len(repo.columns) and stats["metrics"] == 4
    assert stats["values"] > 0
    cols = await vstore.search(COLUMN_COLLECTION, "城市", 3)
    assert "dim_user.city" in [h.key for h in cols]
    mets = await vstore.search(METRIC_COLLECTION, "客单价", 1)
    assert mets[0].key == "客单价"
    hits = await values.search("华南", 3)
    assert ("dim_user.region", "华南") in [(h.column_id, h.value) for h in hits]
