from app.agent.graph import build_graph

from .conftest import make_context, run_graph
from .fakes import RoutingFakeLLM

BASE = {
    "关键词扩展": ['["GMV", "大区"]'],
    "筛选表和字段": ['{"fact_order": ["amount", "status"], "dim_user": ["region"]}'],
    "筛选指标": ['["GMV"]'],
}
GOOD_SQL = (
    "SELECT u.region AS 大区, ROUND(SUM(o.amount), 2) AS GMV FROM fact_order o "
    "JOIN dim_user u ON o.user_id = u.user_id WHERE o.status = '已支付' GROUP BY u.region ORDER BY GMV DESC"
)


async def test_end_to_end_query(knowledge, engine):
    llm = RoutingFakeLLM(script={**BASE, "生成SQL": [f"```sql\n{GOOD_SQL};\n```"]})
    _, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "各大区的GMV")
    assert state["error"] is None
    assert state["result"]["columns"] == ["大区", "GMV"]
    assert {r[0] for r in state["result"]["rows"]} == {"华北", "华东", "华南", "西南", "西北"}
    # 生成 SQL 的提示词里带上了口径和命中的取值
    gen_prompt = next(p for p in llm.prompts if "【任务：生成SQL】" in p)
    assert "fact_order.status = '已支付'" in gen_prompt and "SQLite" in gen_prompt


async def test_validation_error_is_corrected(knowledge, engine):
    bad = GOOD_SQL.replace("u.region", "u.area")
    llm = RoutingFakeLLM(script={**BASE, "生成SQL": [bad], "纠正SQL": [GOOD_SQL]})
    _, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "各大区的GMV")
    assert llm.calls.count("纠正SQL") == 1
    assert state["result"]["rows"]
    correct_prompt = next(p for p in llm.prompts if "【任务：纠正SQL】" in p)
    assert "area" in correct_prompt  # 报错信息带给了模型


async def test_validation_failure_reports_error_status(knowledge, engine):
    """回归用例：校验失败时进度不能写成 success。"""
    bad = GOOD_SQL.replace("u.region", "u.area")
    llm = RoutingFakeLLM(script={**BASE, "生成SQL": [bad], "纠正SQL": [GOOD_SQL]})
    events, _ = await run_graph(build_graph(), make_context(knowledge, engine, llm), "各大区的GMV")
    validate = [e for e in events if e["step"] == "校验 SQL"]
    assert [e["status"] for e in validate][:2] == ["running", "error"]
    assert "area" in validate[1]["detail"]


async def test_corrected_sql_is_revalidated_until_it_passes(knowledge, engine):
    bad1 = GOOD_SQL.replace("u.region", "u.area")
    bad2 = GOOD_SQL.replace("o.amount", "o.money")
    llm = RoutingFakeLLM(script={**BASE, "生成SQL": [bad1], "纠正SQL": [bad2, GOOD_SQL]})
    events, state = await run_graph(build_graph(max_retries=2), make_context(knowledge, engine, llm), "各大区的GMV")
    assert llm.calls.count("纠正SQL") == 2
    assert state["retries"] == 2 and state["error"] is None and state["result"]["rows"]
    statuses = [e["status"] for e in events if e["step"] == "校验 SQL"]
    assert statuses == ["running", "error", "running", "error", "running", "success"]


async def test_retry_cap_stops_calling_model(knowledge, engine):
    bad = GOOD_SQL.replace("u.region", "u.area")
    llm = RoutingFakeLLM(script={**BASE, "生成SQL": [bad], "纠正SQL": [bad]})
    events, state = await run_graph(build_graph(max_retries=2), make_context(knowledge, engine, llm), "各大区的GMV")
    assert llm.calls.count("纠正SQL") == 2  # 到上限就停，不会无限循环
    assert "已纠错 2 次" in state["error"]
    assert not any(e["step"] == "执行 SQL" for e in events)  # 没通过校验的 SQL 不会被执行
