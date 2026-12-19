"""内置工具集：以 OpenAI tools 格式暴露给 Agent，含人工确认钩子。"""
from __future__ import annotations

import ast
import operator
from datetime import datetime

# 人工确认才执行的敏感工具集合
CONFIRM_REQUIRED = {"web_search", "send_email"}

TOOL_DEFS: dict[str, dict] = {
    "calculator": {
        "name": "calculator",
        "description": "计算数学表达式，支持 + - * / ** % 和括号。返回精确结果。",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "要求值的数学表达式"}},
            "required": ["expression"],
        },
    },
    "get_time": {
        "name": "get_time",
        "description": "获取当前日期和时间（本机时区）。",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "run_python": {
        "name": "run_python",
        "description": "在安全沙箱中执行 Python 代码并捕获输出。仅支持纯计算与内置函数，禁止文件/网络/import。用于验证算法、数据处理。",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "要执行的 Python 代码"}},
            "required": ["code"],
        },
    },
    "web_search": {
        "name": "web_search",
        "description": "联网搜索最新信息。这是模拟工具，返回占位结果（演示人工确认流程）。",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "搜索关键词"}},
            "required": ["query"],
        },
    },
}

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("表达式含不支持的运算")


def execute(name: str, arguments: dict) -> str:
    """执行工具，返回字符串结果。"""
    if name == "calculator":
        expr = arguments.get("expression", "")
        try:
            value = _eval_node(ast.parse(expr, mode="eval").body)
            return f"计算结果：{expr} = {value}"
        except Exception as e:
            return f"计算失败：{e}"
    if name == "get_time":
        return datetime.now().strftime("当前时间：%Y-%m-%d %H:%M:%S")
    if name == "run_python":
        from sandbox import run as sandbox_run, SandboxError
        code = arguments.get("code", "")
        try:
            return "执行结果：\n" + sandbox_run(code)
        except SandboxError as e:
            return f"沙箱安全拦截：{e}"
    if name == "web_search":
        return f"[模拟搜索] 关于「{arguments.get('query', '')}」：演示环境未接入真实搜索，正式部署可接入联网搜索服务。"
    return f"未知工具：{name}"


def needs_confirmation(name: str) -> bool:
    return name in CONFIRM_REQUIRED


def tools_for_agent(tool_names: list[str]) -> list[dict]:
    from gateway import tools_to_openai
    return tools_to_openai([TOOL_DEFS[n] for n in tool_names if n in TOOL_DEFS])
