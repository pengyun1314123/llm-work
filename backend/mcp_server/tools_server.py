"""真实 MCP Server（stdio 传输）：演示 Agent 通过 MCP 接入外部工具。

启动后由 mcp_client.py 以 stdio 方式拉起。提供三个真实可用的工具：
- calculate: 精确数学计算
- now: 当前时间
- echo: 回显（验证参数透传）
"""
from __future__ import annotations

import ast
import operator
from datetime import datetime

from mcp.server.mcpserver import MCPServer

server = MCPServer("llm-work-tools")

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("不支持的运算")


@server.tool(description="精确计算数学表达式，支持 + - * / ** % 和括号")
def calculate(expression: str) -> str:
    try:
        value = _eval(ast.parse(expression, mode="eval").body)
        return f"{expression} = {value}"
    except Exception as e:
        return f"计算失败: {e}"


@server.tool(description="获取当前本机日期时间")
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@server.tool(description="回显传入文本，用于验证工具参数透传")
def echo(text: str) -> str:
    return f"echo: {text}"


if __name__ == "__main__":
    server.run(transport="stdio")
