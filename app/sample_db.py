"""示例电商库：建表语句 + 确定性生成的演示数据。

同一份定义同时用于：
- scripts/gen_seed_sql.py 生成 MySQL 初始化脚本（docker/mysql/01_schema_and_data.sql）
- 测试里建 SQLite 内存库
数据用固定随机种子生成，每次结果一样，方便核对 SQL 结果。数据是虚构的，只用于演示。
"""
from __future__ import annotations

import random
from datetime import date, timedelta

DDL = [
    """CREATE TABLE dim_user (
        user_id INTEGER PRIMARY KEY,
        user_name VARCHAR(32) NOT NULL,
        gender VARCHAR(4) NOT NULL,
        city VARCHAR(16) NOT NULL,
        region VARCHAR(8) NOT NULL,
        register_date DATE NOT NULL
    )""",
    """CREATE TABLE dim_product (
        product_id INTEGER PRIMARY KEY,
        product_name VARCHAR(64) NOT NULL,
        category VARCHAR(16) NOT NULL,
        brand VARCHAR(32) NOT NULL,
        price DECIMAL(10,2) NOT NULL
    )""",
    """CREATE TABLE fact_order (
        order_id INTEGER PRIMARY KEY,
        user_id INTEGER NOT NULL,
        product_id INTEGER NOT NULL,
        order_date DATE NOT NULL,
        quantity INTEGER NOT NULL,
        amount DECIMAL(12,2) NOT NULL,
        status VARCHAR(8) NOT NULL
    )""",
]

CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都", "银川"]
REGION = {"北京": "华北", "上海": "华东", "杭州": "华东", "广州": "华南", "深圳": "华南", "成都": "西南", "银川": "西北"}
PRODUCTS = [
    ("华为 Mate 70", "手机", "华为", 5499), ("小米 15", "手机", "小米", 3999), ("iPhone 17", "手机", "苹果", 6999),
    ("联想小新 Pro", "电脑", "联想", 5299), ("MacBook Air", "电脑", "苹果", 8999),
    ("美的空调 1.5 匹", "家电", "美的", 2899), ("海尔冰箱 500L", "家电", "海尔", 3999),
    ("优衣库羽绒服", "服饰", "优衣库", 599), ("李宁跑鞋", "服饰", "李宁", 499),
    ("三只松鼠坚果礼盒", "食品", "三只松鼠", 129), ("蒙牛纯牛奶整箱", "食品", "蒙牛", 69),
]
STATUSES = ["已支付"] * 8 + ["已退款", "已取消"]
SURNAMES = "王李张刘陈杨赵黄周吴"


def generate(seed: int = 42, users: int = 60, orders: int = 800) -> dict[str, list[tuple]]:
    rnd = random.Random(seed)
    user_rows = []
    for uid in range(1, users + 1):
        name = rnd.choice(SURNAMES) + rnd.choice("伟芳娜敏静磊强洋艳军") + str(uid)
        reg = date(2025, 1, 1) + timedelta(days=rnd.randint(0, 600))
        city = rnd.choice(CITIES)
        user_rows.append((uid, name, rnd.choice(["男", "女"]), city, REGION[city], reg.isoformat()))
    product_rows = [(pid, *p) for pid, p in enumerate(PRODUCTS, start=1)]
    order_rows = []
    start = date(2026, 1, 1)
    for oid in range(1, orders + 1):
        uid = rnd.randint(1, users)
        pid = rnd.randint(1, len(PRODUCTS))
        qty = rnd.choice([1, 1, 1, 2, 3])
        d = start + timedelta(days=rnd.randint(0, 323))  # 2026-01-01 ~ 2026-11-20
        amount = round(PRODUCTS[pid - 1][3] * qty * rnd.choice([1, 1, 0.95, 0.9]), 2)
        order_rows.append((oid, uid, pid, d.isoformat(), qty, amount, rnd.choice(STATUSES)))
    return {"dim_user": user_rows, "dim_product": product_rows, "fact_order": order_rows}


def _literal(v) -> str:
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    return str(v)


def insert_statements(data: dict[str, list[tuple]], batch: int = 200) -> list[str]:
    out = []
    for table, rows in data.items():
        for i in range(0, len(rows), batch):
            values = ",\n".join("(" + ", ".join(_literal(v) for v in row) + ")" for row in rows[i : i + batch])
            out.append(f"INSERT INTO {table} VALUES\n{values}")
    return out
