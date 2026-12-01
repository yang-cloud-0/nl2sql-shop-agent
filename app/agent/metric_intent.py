"""在电商语义层里确定用户明确给出的指标和订单状态范围。"""
from __future__ import annotations

import re

from ..meta import MetaRepository, MetricMeta

_ALL_ORDER_STATES = re.compile(
    r"(?:不论|不管|不限|不限制|不区分|不考虑|忽略)(?:订单)?状态"
    r"|(?:订单)?状态(?:不限|不限制|任意)"
    r"|(?:全部|所有)(?:订单状态|订单)|(?:含|包括|包含)(?:已)?退款(?:和|或|、)(?:已)?取消"
)
_ORDER_SCOPE = re.compile(r"已退款|已取消|退款订单|取消订单|按(?:订单)?状态|(?:不含|排除)已支付")
_CATALOG_TOPIC = re.compile(r"商品|产品|型号|品牌|品类|类目")
_CATALOG_QUERY = re.compile(r"有哪些|哪个|哪些|多少|几个|几种|几款|总数|清单|目录|列出|最贵|最便宜")
_LIST_PRICE = re.compile(r"标价|定价|价格|单价")
_NON_CATALOG = re.compile(r"订单|下单|下过单|用户|销量|购买|买过|卖出|售出|畅销|热销|销售|营收|退款|退货|实付|支付|成交")
_BUYER_COUNT = re.compile(r"(?:多少|几)(?:个|位|名)?(?:用户|买家|顾客|客户)|(?:用户|买家|顾客|客户)(?:人数|数|有多少)")
_PURCHASE = re.compile(r"购买|买过|下单|下过单|付款|支付|退款|(?:买家|顾客|客户)(?:数|有多少)")


def mentions_metric(question: str, metric: MetricMeta) -> bool:
    for name in (metric.name, *metric.alias):
        if not name:
            continue
        if name.isascii() and name.isalnum():
            if re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", question, re.IGNORECASE | re.ASCII):
                return True
        elif name in question:
            return True
    return False


def explicit_order_count(question: str, repo: MetaRepository) -> MetricMeta | None:
    metric = repo.metrics.get("订单量")
    return metric if metric and mentions_metric(question, metric) else None


def all_order_states(question: str) -> bool:
    return bool(_ALL_ORDER_STATES.search(question))


def explicit_order_scope(question: str) -> bool:
    return all_order_states(question) or bool(_ORDER_SCOPE.search(question))


def catalog_only(question: str, repo: MetaRepository) -> bool:
    """仅在题干有明确目录特征且没有交易或指标线索时跳过指标选择。"""
    catalog_signal = _LIST_PRICE.search(question) or (_CATALOG_TOPIC.search(question) and _CATALOG_QUERY.search(question))
    return bool(catalog_signal and not _NON_CATALOG.search(question)
                and not any(mentions_metric(question, metric) for metric in repo.metrics.values()))


def purchaser_count_only(question: str, repo: MetaRepository) -> bool:
    """交易问题明确以用户为计数对象，且没有同时询问订单量等指标。"""
    return bool(_BUYER_COUNT.search(question) and _PURCHASE.search(question)
                and not any(mentions_metric(question, metric) for metric in repo.metrics.values()))
