"""离线回放：把指标口径检查套在 v2 评测里模型真实生成的 40 条 SQL 上，看它会拦下哪些。

不调用模型，只回答两个问题：
1. 检查器能不能抓到已知的“漏口径”错题（#4、#25、#29、#34）？
2. 检查器会不会误伤原本判对的 SQL（误报会让正确答案被送去“纠错”，反而改坏）？

近似说明：线上流程里指标来自召回 + 过滤节点；回放时没有跑召回，
用“问题里出现了指标名或别名”来近似决定涉及哪些指标。

    python -m scripts.replay_metric_check
"""
import json
from pathlib import Path

from app.agent.metric_check import missing_conditions
from app.meta import MetaRepository

RECORD = Path("eval/records/v2-retry2.json")


def metrics_in_question(repo: MetaRepository, question: str) -> list[dict]:
    hits = []
    for m in repo.metrics.values():
        if any(w and w in question for w in [m.name, *m.alias]):
            hits.append({"name": m.name, "condition": m.condition})
    return hits


def main() -> None:
    repo = MetaRepository.from_yaml("meta/meta.yaml")
    cases = json.loads(RECORD.read_text(encoding="utf-8"))["cases"]
    flagged_wrong, flagged_right = [], []
    for c in cases:
        problems = missing_conditions(c["sql"], metrics_in_question(repo, c["q"]))
        if problems:
            (flagged_right if c["correct"] else flagged_wrong).append((c["id"], c["q"], problems))
    wrong = [c["id"] for c in cases if not c["correct"]]
    print(f"原错题 {len(wrong)} 道：{wrong}")
    print(f"检查器拦下的错题：{[i for i, *_ in flagged_wrong]}")
    print(f"检查器误报的对题：{[i for i, *_ in flagged_right]}")
    for i, q, p in flagged_wrong + flagged_right:
        print(f"  #{i} {q} -> {p}")


if __name__ == "__main__":
    main()
