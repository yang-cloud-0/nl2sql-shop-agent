from app.meta import MetaRepository


def test_meta_loads_and_key_columns():
    repo = MetaRepository.from_yaml("meta/meta.yaml")
    assert set(repo.tables) == {"fact_order", "dim_user", "dim_product"}
    keys = {c.column_id for c in repo.key_columns("fact_order")}
    assert keys == {"fact_order.order_id", "fact_order.user_id", "fact_order.product_id"}
    assert repo.columns["fact_order.user_id"].ref == "dim_user.user_id"
    # 指标引用的字段都必须真实存在，防止 yaml 写错
    for m in repo.metrics.values():
        assert all(c in repo.columns for c in m.relevant_columns), m.name
