"""配置：模型、端点、Agent 定义。所有 API Key 从环境变量读取，绝不落盘。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class ModelProvider:
    name: str
    base_url: str
    api_key_env: str
    models: list[str]
    default_model: str
    alt_key_env: str | None = None  # 兼容的环境变量名

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env) or ""
        if not key and self.alt_key_env:
            key = os.environ.get(self.alt_key_env) or ""
        return key


DEEPSEEK = ModelProvider(
    name="deepseek",
    base_url="https://api.deepseek.com/v1",
    api_key_env="DEEPSEEKAPIKEY",
    alt_key_env="DEEPSEEK_API_KEY",
    models=["deepseek-chat", "deepseek-reasoner"],
    default_model="deepseek-chat",
)

ZHIPU = ModelProvider(
    name="zhipu",
    base_url="https://open.bigmodel.cn/api/paas/v4",
    api_key_env="ZAPIKEY",
    alt_key_env="ZHIPU_API_KEY",
    models=["glm-4-flash", "glm-4.5-flash", "glm-4-plus"],
    default_model="glm-4-flash",
)

PROVIDERS: dict[str, ModelProvider] = {p.name: p for p in (DEEPSEEK, ZHIPU)}


# ---- 内置 Agent 注册表（可从配置扩展）----
@dataclass
class AgentSpec:
    id: str
    name: str
    description: str
    system_prompt: str
    tools: list[str] = field(default_factory=list)
    preferred_provider: str = "deepseek"
    use_mcp: bool = False  # 是否挂载 MCP Server 的外部工具
    can_delegate: bool = False  # 是否可把子任务委派给其他 Agent（A2A）
    use_a2ui: bool = False  # 是否可生成声明式 UI 组件（A2UI）
    use_rag: bool = False  # 是否挂载私有知识库检索工具（RAG）


AGENTS: dict[str, AgentSpec] = {
    "general": AgentSpec(
        id="general",
        name="通用助理",
        description="回答常识、知识问答、日常问题，无所不能的通用助手",
        system_prompt="你是一个专业、简洁、友好的通用助理。回答准确、结构化，使用中文。",
        tools=["web_search"],
        preferred_provider="deepseek",
        can_delegate=True,
        use_rag=True,
    ),
    "coder": AgentSpec(
        id="coder",
        name="编程助手",
        description="写代码、调试、代码审查、解释技术概念、算法与架构设计",
        system_prompt=(
            "你是资深软件工程师。写完整可运行的代码，解释关键思路，指出潜在问题。"
            "使用中文回答，代码块标明语言。"
        ),
        tools=["run_python", "web_search"],
        preferred_provider="deepseek",
        use_mcp=True,
    ),
    "writer": AgentSpec(
        id="writer",
        name="写作助手",
        description="写文章、润色文案、翻译、起标题、生成报告与总结",
        system_prompt="你是专业中文写作助手。文字流畅、有条理，按需求调整风格与长度。",
        tools=[],
        preferred_provider="zhipu",
    ),
    "analyst": AgentSpec(
        id="analyst",
        name="数据分析助手",
        description="数据分析、统计计算、数字运算、公式推导",
        system_prompt="你是数据分析师。用 Python 工具做精确计算，给出结论与过程，使用中文。展示数据时用 render_ui 生成表格/图表/指标卡。",
        tools=["calculator"],
        preferred_provider="deepseek",
        use_a2ui=True,
    ),
}


def agent_catalog() -> list[dict]:
    return [
        {
            "id": a.id,
            "name": a.name,
            "description": a.description,
            "tools": a.tools,
            "preferred_provider": a.preferred_provider,
            "use_mcp": a.use_mcp,
            "can_delegate": a.can_delegate,
            "use_rag": a.use_rag,
            "use_a2ui": a.use_a2ui,
        }
        for a in AGENTS.values()
    ]
