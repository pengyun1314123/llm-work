"""MCP Client：以 stdio 方式拉起 MCP Server，发现工具并代理调用。

这就是"让 Agent 连接外部工具标准协议"的落地。工具以 OpenAI tools 格式
暴露给模型，调用时经 MCP 协议回写到真实 Server 执行。
"""
from __future__ import annotations

import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_SCRIPT = Path(__file__).parent / "mcp_server" / "tools_server.py"


class MCPBridge:
    """管理与一个 stdio MCP Server 的会话（进程级单例）。"""

    def __init__(self):
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._tools: list[dict] = []

    async def connect(self) -> list[dict]:
        """建立连接并列出工具，返回 OpenAI tools 格式定义。"""
        if self._session:
            return self._openai_tools()
        self._stack = AsyncExitStack()
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER_SCRIPT)],
            env={**os.environ},
        )
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()
        listed = await self._session.list_tools()
        self._tools = [
            {
                "name": t.name,
                "description": t.description or "",
                # MCP 2.x 字段为 input_schema（1.x 为 inputSchema）
                "inputSchema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {},
            }
            for t in listed.tools
        ]
        return self._openai_tools()

    def _openai_tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
            for t in self._tools
        ]

    async def call(self, name: str, arguments: dict) -> str:
        if not self._session:
            await self.connect()
        result = await self._session.call_tool(name, arguments)
        parts = []
        for block in result.content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "\n".join(parts) if parts else "(工具无文本输出)"

    async def close(self):
        if self._stack:
            await self._stack.aclose()
            self._stack = None
            self._session = None


_bridge: MCPBridge | None = None


def get_bridge() -> MCPBridge:
    global _bridge
    if _bridge is None:
        _bridge = MCPBridge()
    return _bridge
