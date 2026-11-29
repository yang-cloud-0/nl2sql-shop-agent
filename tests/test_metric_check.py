"""指标口径检查：漏了口径条件要走纠错；用户明确要别的取值时不强加口径。"""
from app.agent.graph import build_graph
from app.agent.metric_check import missing_conditions, parse_condition

from .conftest import make_context, run_graph
from .fakes import RoutingFakeLLM

ORDERS = {"name": "订单量", "condition": "fact_order.status = '已支付'"}
REFUND_RATE = {"name": "退款率", "condition": ""}


def test_parse_condition():
    assert parse_condition("fact_order.status = '已支付'") == ("status", {"已支付"})
    assert parse_condition("status IN ('已支付', '已发货')") == ("status", {"已支付", "已发货"})
    assert parse_condition("") is None
    assert parse_condition("a = 1 OR b = 2") is None  # 复杂条件不检查，宁可漏检不误判
    assert parse_condition("NOT (status = '已支付')") is None


def test_detects_missing_condition():
    sql = "SELECT COUNT(order_id) FROM fact_order"
    problems = missing_conditions(sql, [ORDERS])
    assert len(problems) == 1 and "订单量" in problems[0]


def test_condition_with_alias_or_in_case_counts_as_present():
    assert missing_conditions("SELECT COUNT(o.order_id) FROM fact_order o WHERE o.status = '已支付'", [ORDERS]) == []
    assert missing_conditions(
        "SELECT SUM(CASE WHEN status = '已支付' THEN 1 ELSE 0 END) FROM fact_order", [ORDERS]) == []
    assert missing_conditions("SELECT COUNT(*) FROM fact_order WHERE '已支付' = status", [ORDERS]) == []


def test_explicit_other_value_is_respected():
    # 用户问“退款订单有多少”，SQL 明确筛选已退款，不能被强行改成已支付
    assert missing_conditions("SELECT COUNT(*) FROM fact_order WHERE status = '已退款'", [ORDERS]) == []


def test_bare_projection_and_negation_do_not_satisfy_condition():
    assert missing_conditions("SELECT status = '已支付', COUNT(*) FROM fact_order GROUP BY status", [ORDERS])
    assert missing_conditions("SELECT COUNT(*) FROM fact_order WHERE status NOT IN ('已支付')", [ORDERS])
    assert missing_conditions(
        "SELECT COUNT(*) FROM fact_order o JOIN dim_user u ON o.user_id = u.user_id AND o.status = '已支付'",
        [ORDERS],
    ) == []


def test_metric_without_condition_is_skipped():
    assert missing_conditions("SELECT COUNT(*) FROM fact_order", [REFUND_RATE]) == []


BASE = {
    "关键词扩展": ['["订单量", "大区"]'],
    "筛选表和字段": ['{"fact_order": ["order_id", "status"], "dim_user": ["region"]}'],
    "筛选指标": ['["订单量"]'],
}
MISSING = ("SELECT u.region, COUNT(o.order_id) AS 订单量 FROM fact_order o "
           "JOIN dim_user u ON o.user_id = u.user_id GROUP BY u.region")
FIXED = MISSING.replace("GROUP BY", "WHERE o.status = '已支付' GROUP BY")


async def test_missing_condition_goes_through_correction(knowledge, engine):
    llm = RoutingFakeLLM(script={**BASE, "生成SQL": [MISSING], "纠正SQL": [FIXED]})
    events, state = await run_graph(build_graph(), make_context(knowledge, engine, llm), "各大区的订单量")
    assert llm.calls.count("纠正SQL") == 1
    assert state["error"] is None and "已支付" in state["sql"]
    correct_prompt = next(p for p in llm.prompts if "【任务：纠正SQL】" in p)
    assert "口径要求" in correct_prompt  # 漏掉的口径作为错误信息交给了模型


async def test_check_can_be_disabled_for_ablation(knowledge, engine):
    llm = RoutingFakeLLM(script={**BASE, "生成SQL": [MISSING], "纠正SQL": [FIXED]})
    ctx = make_context(knowledge, engine, llm)
    ctx.settings.check_metric_conditions = False
    _, state = await run_graph(build_graph(), ctx, "各大区的订单量")
    assert llm.calls.count("纠正SQL") == 0 and "已支付" not in state["sql"]


def test_replay_on_real_v2_outputs_catches_known_errors_without_false_positives():
    """在 v2 评测里模型真实生成的 40 条 SQL 上回放：4 道漏口径题全部拦下，31 道对题零误报。"""
    import json
    from pathlib import Path

    from app.meta import MetaRepository
    from scripts.replay_metric_check import RECORD, metrics_in_question

    repo = MetaRepository.from_yaml("meta/meta.yaml")
    cases = json.loads(Path(RECORD).read_text(encoding="utf-8"))["cases"]
    flagged = {c["id"]: c["correct"] for c in cases
               if missing_conditions(c["sql"], metrics_in_question(repo, c["q"]))}
    assert {i for i, ok in flagged.items() if not ok} == {4, 25, 29, 34}
    assert not any(flagged.values())
