"""生成 MySQL 初始化脚本：python scripts/gen_seed_sql.py"""
from pathlib import Path

from app.sample_db import DDL, generate, insert_statements

out = Path(__file__).resolve().parent.parent / "docker" / "mysql" / "01_schema_and_data.sql"
parts = ["SET NAMES utf8mb4;", "USE shop_dw;"]
parts += [d.strip() + " DEFAULT CHARSET=utf8mb4;" for d in DDL]
parts += ["CREATE INDEX idx_order_date ON fact_order(order_date);", "CREATE INDEX idx_order_user ON fact_order(user_id);"]
parts += [s + ";" for s in insert_statements(generate())]
out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
print(f"写入 {out}")
