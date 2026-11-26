"""按提示词里的【任务：xxx】标记路由的假模型，测试不依赖真实大模型。"""
from __future__ import annotations

import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class RoutingFakeLLM(BaseChatModel):
    # 任务名 → 依次返回的回复列表；用完后重复最后一条
    script: dict[str, list[str]] = Field(default_factory=dict)
    calls: list[str] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "routing-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = "\n".join(str(m.content) for m in messages)
        m = re.search(r"【任务：(.+?)】", prompt)
        task = m.group(1) if m else "unknown"
        self.calls.append(task)
        self.prompts.append(prompt)
        replies = self.script.get(task)
        if not replies:
            raise RuntimeError(f"假模型没有为任务 {task} 准备回复")
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


DEFAULT_SQL = "SELECT COUNT(*) AS 订单数 FROM fact_order"


def script(**overrides: list[str]) -> dict[str, list[str]]:
    """完整链路的默认回复，各测试只覆盖自己关心的任务。"""
    base = {
        "关键词扩展": ["[]"],
        "筛选表和字段": ["{}"],
        "筛选指标": ["[]"],
        "生成SQL": [DEFAULT_SQL],
        "纠正SQL": [DEFAULT_SQL],
    }
    base.update(overrides)
    return base
