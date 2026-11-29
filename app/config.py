"""集中配置：全部从环境变量 / .env 读取。"""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    dw_url: str = "mysql+aiomysql://readonly:readonly123@127.0.0.1:3306/shop_dw"
    qdrant_url: str = "http://127.0.0.1:6333"
    es_url: str = "http://127.0.0.1:9200"

    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout: float = 60

    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 512
    embedding_batch_size: int = 10  # 单次请求最多几条文本，百炼上限是 10

    meta_path: str = "meta/meta.yaml"
    # 召回参数
    column_top_k: int = 5
    metric_top_k: int = 3
    value_top_k: int = 5
    # 纠错最多重试次数（校验回边上限）
    max_sql_retries: int = 2
    # 校验时检查指标口径条件是否带上（漏了就走纠错）；评测对照时可以关掉
    check_metric_conditions: bool = True
    # 未写 LIMIT 时自动追加的行数上限
    default_limit: int = 200


@lru_cache
def get_settings() -> Settings:
    return Settings()
