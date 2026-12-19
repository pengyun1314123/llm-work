"""生成式 UI（A2UI 语义的轻量实现）。

A2UI 定义"UI 长什么样"（声明式组件树），AG-UI 负责把它作为事件流推送到前端。
Agent 通过 render_ui 工具输出组件树，前端受控渲染（前端校验后挂载，不执行任意代码）。
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Component(BaseModel):
    type: str  # card | metric | table | chart | text
    props: dict = Field(default_factory=dict)
    children: list["Component"] = Field(default_factory=list)


Component.model_rebuild()


def render_ui_tool_def() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "render_ui",
            "description": (
                "生成结构化 UI 组件来展示数据（比纯文本更直观）。当用户要查看表格、图表、指标卡时使用。"
                "组件类型：metric(指标卡,props:label/value)、table(props:columns/rows)、"
                "chart(props:chart_type/labels/values)、card(props:title,children 包含子组件)。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "component": {
                        "type": "object",
                        "description": "A2UI 组件树，格式见 description",
                        "properties": {
                            "type": {"type": "string", "enum": ["card", "metric", "table", "chart", "text"]},
                            "props": {"type": "object"},
                            "children": {"type": "array", "items": {"type": "object"}},
                        },
                        "required": ["type"],
                    }
                },
                "required": ["component"],
            },
        },
    }


def validate_component(raw: dict) -> dict:
    """前端挂载前的服务端校验：只保留白名单类型与合法 props。"""
    allowed = {"card", "metric", "table", "chart", "text"}
    ctype = raw.get("type", "text")
    if ctype not in allowed:
        ctype = "text"
    props = raw.get("props", {})
    if not isinstance(props, dict):
        props = {}
    children = raw.get("children", [])
    if not isinstance(children, list):
        children = []
    return {
        "type": ctype,
        "props": props,
        "children": [validate_component(c) for c in children if isinstance(c, dict)][:20],
    }
