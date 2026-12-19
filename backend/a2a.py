"""多 Agent 协作（A2A v1.0 语义的轻量实现）。

- Agent Card：遵循 A2A 的能力发现文档（JSON），描述每个 Agent 的技能。
- 委派：一个 Agent 可通过 delegate_to_agent 工具把子任务交给另一个 Agent，
  子 Agent 用同一个编排器执行，结果回传。这就是 A2A 的 Agent↔Agent 协作。
- 用 Pydantic 表达 Agent Card（A2A 的 wire format 是 JSON），避免 protobuf 重依赖。
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from config import AGENTS


class AgentSkill(BaseModel):
    id: str
    name: str
    description: str


class AgentCapabilities(BaseModel):
    streaming: bool = True
    delegate: bool = True


class AgentCard(BaseModel):
    """A2A Agent Card：能力发现文档。"""
    name: str
    description: str
    version: str = "1.0"
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    skills: list[AgentSkill] = Field(default_factory=list)


def build_cards() -> dict[str, AgentCard]:
    cards = {}
    for a in AGENTS.values():
        skills = [
            AgentSkill(id=t, name=t, description=f"调用 {t} 工具")
            for t in a.tools
        ] or [AgentSkill(id="chat", name="对话", description="通用对话能力")]
        cards[a.id] = AgentCard(
            name=a.name,
            description=a.description,
            skills=skills,
            capabilities=AgentCapabilities(streaming=True, delegate=True),
        )
    return cards


CARDS = build_cards()


def card_document() -> dict:
    """返回 A2A 能力发现文档（/.well-known/agent.json 风格）。

    每次调用实时重建：自定义 Agent 注册/删除后立即生效（热插拔）。
    """
    return {aid: card.model_dump() for aid, card in build_cards().items()}


def delegate_tool_def() -> dict:
    """给 Agent 用的委派工具定义（OpenAI tools 格式）。"""
    return {
        "type": "function",
        "function": {
            "name": "delegate_to_agent",
            "description": (
                "把子任务委派给另一个专门的 Agent 执行。当你需要其他 Agent 的专业能力时使用。"
                "返回该 Agent 完成子任务的结果。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_id": {
                        "type": "string",
                        "description": "目标 Agent 的 id，可选值见能力发现文档",
                        "enum": [a.id for a in AGENTS.values()],
                    },
                    "task": {"type": "string", "description": "交给目标 Agent 的完整子任务描述"},
                },
                "required": ["agent_id", "task"],
            },
        },
    }
