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


def test_ordered_columns_detect_swapped_counts_and_preserve_duplicate_rows():
    expected = [["手机", 34, 43], ["电脑", 18, 22]]
    swapped = [["手机", 43, 34], ["电脑", 22, 18]]
    assert same_result(swapped, expected)
    assert not same_result(swapped, expected, ordered_columns=True)
    assert same_result(list(reversed(expected)), expected, ordered_columns=True)
    assert not same_result(expected + expected[:1], expected, ordered_columns=True)


async def test_harness_scores_oracle_and_wrong_answers(knowledge, engine):
    cases = load_cases()[:3]
    oracle = RoutingFakeLLM(script=script(**{"生成SQL": [c["gold_sql"] for c in cases]}))
    report = await evaluate(make_context(knowledge, engine, oracle), cases, "oracle")
    assert report.accuracy == 1.0 and report.executable_rate == 1.0
    wrong = RoutingFakeLLM(script=script(**{"生成SQL": ["SELECT 1"]}))
    report = await evaluate(make_context(knowledge, engine, wrong), cases, "wrong")
    # 第 1 题题干写了“已支付”，SELECT 1 没有状态过滤，会被取值/状态校验拦下走纠错，最终不可执行
    assert report.accuracy == 0.0 and report.cases[0].retries > 0


async def test_evaluator_reuses_only_the_declared_session(knowledge, engine):
    cities = ["北京", "成都", "上海"]
    sql = [f"SELECT COUNT(*) FROM dim_user WHERE city = '{city}'" for city in cities]
    cases = [
        {"id": 1, "session": "A", "question": "北京有多少用户", "gold_sql": sql[0]},
        {"id": 2, "session": "B", "question": "成都有多少用户", "gold_sql": sql[1]},
        {"id": 3, "session": "A", "question": "那上海呢？", "gold_sql": sql[2]},
    ]
    llm = RoutingFakeLLM(script=script(生成SQL=sql, 改写追问=["上海有多少用户"]))
    report = await evaluate(make_context(knowledge, engine, llm), cases, "sessions", ordered_columns=True)
    assert report.accuracy == 1.0
    assert [c.turn for c in report.cases] == [1, 1, 2]
    assert report.cases[2].executed_question == "上海有多少用户"
    assert report.cases[2].returned == report.cases[2].expected
    rewrites = [p for p in llm.prompts if "【任务：改写追问】" in p]
    assert len(rewrites) == 1 and "北京有多少用户" in rewrites[0] and "成都" not in rewrites[0]


async def test_evaluator_does_not_grade_stale_rows_after_failed_followup(knowledge, engine):
    cases = [
        {"id": 1, "session": "A", "question": "用户有多少", "gold_sql": "SELECT COUNT(*) FROM dim_user"},
        {"id": 2, "session": "A", "question": "再查一次", "gold_sql": "SELECT COUNT(*) FROM dim_user"},
    ]
    llm = RoutingFakeLLM(script=script(
        生成SQL=[cases[0]["gold_sql"], "SELECT unknown_column FROM dim_user"],
        改写追问=["再查一次用户有多少"],
    ))
    report = await evaluate(make_context(knowledge, engine, llm), cases, "failed-followup", max_retries=0)
    assert report.cases[0].correct
    result = report.cases[1]
    assert not result.correct and not result.executable and result.returned is None
    assert result.error and "unknown_column" in result.error
