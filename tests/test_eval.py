"""评测脚本本身的测试：标准答案都能执行；判分逻辑正确。真实模型的分数需要配置密钥后用 scripts/eval.py 跑。"""
from app.db import run_query
from app.evaluation import evaluate, load_cases, same_result

from .conftest import make_context
from .fakes import RoutingFakeLLM, script


async def test_all_gold_sql_runs_and_returns_rows(engine):
    cases = load_cases()
    assert len(cases) == 40 and len({c["id"] for c in cases}) == 40
    for c in cases:
        res = await run_query(engine, c["gold_sql"])
        assert res["rows"] and res["rows"][0][0] is not None, c["id"]


def test_same_result_ignores_order_and_column_names():
    assert same_result([["华北", 10.0], ["华南", 5]], [[5.0, "华南"], ["华北", "10.00"]])
    assert not same_result([["华北", 10.0]], [["华北", 10.5]])
    assert same_result([[0.12345]], [[0.1235]])


async def test_harness_scores_oracle_and_wrong_answers(knowledge, engine):
    cases = load_cases()[:3]
    oracle = RoutingFakeLLM(script=script(**{"生成SQL": [c["gold_sql"] for c in cases]}))
    report = await evaluate(make_context(knowledge, engine, oracle), cases, "oracle")
    assert report.accuracy == 1.0 and report.executable_rate == 1.0
    wrong = RoutingFakeLLM(script=script(**{"生成SQL": ["SELECT 1"]}))
    report = await evaluate(make_context(knowledge, engine, wrong), cases, "wrong")
    assert report.executable_rate == 1.0 and report.accuracy == 0.0
