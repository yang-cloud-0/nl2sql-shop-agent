"""从改写后的问题和已索引取值中识别明确的单品牌、单品类组合。"""
from __future__ import annotations

import re

import jieba

from ..stores import ValueSearch

BRAND_COLUMN = "dim_product.brand"
CATEGORY_COLUMN = "dim_product.category"
_AMBIGUOUS_SCOPE = re.compile(r"(?:全|全部|所有|其他|不限|任意)\s*品类|品类不限|按品类|各品类|排除|不含|不看|不要|对比")
_COORDINATION = re.compile(r"\s*(?:和|及|与|或|、)")


async def recall_product_scope(question: str, index: ValueSearch) -> dict[str, str]:
    """只接受题中相邻的真实品牌、品类值，不把推荐或模糊匹配当作过滤条件。"""
    if _AMBIGUOUS_SCOPE.search(question):
        return {}
    words = {word for word in jieba.lcut_for_search(question) if any(char.isalnum() for char in word)}
    hits = await index.exact({BRAND_COLUMN, CATEGORY_COLUMN}, words)
    brands = {hit.value for hit in hits if hit.column_id == BRAND_COLUMN}
    categories = {hit.value for hit in hits if hit.column_id == CATEGORY_COLUMN}
    if len(brands) != 1 or len(categories) != 1:
        return {}
    brand, category = next(iter(brands)), next(iter(categories))
    pair = rf"{re.escape(brand)}\s*(?:品牌\s*)?(?:的\s*)?{re.escape(category)}"
    if (match := re.search(pair, question)) and not _COORDINATION.match(question[match.end():]):
        return {"brand": brand, "category": category}
    return {}
