"""核心逻辑单元测试：不依赖真实 API，验证事件、工具、意图降级、网关参数。"""
import asyncio
import json
import os
import pytest

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import AGENTS, PROVIDERS, agent_catalog
from events import SSEEncoder, custom, run_started, text_content, text_start
from tools import execute, needs_confirmation, tools_for_agent
from intent import _rule_route


def test_agents_registered():
    ids = {a.id for a in AGENTS.values()}
    assert {"general", "coder", "writer", "analyst"} <= ids
    assert len(agent_catalog()) == len(AGENTS)


def test_sse_encoding():
    frame = SSEEncoder.encode(run_started("t1", "r1"))
    assert frame.startswith("data: ")
    assert frame.endswith("\n\n")
    data = json.loads(frame[6:].strip())
    assert data["type"] == "RUN_STARTED"
    assert data["threadId"] == "t1"
    assert "raw_event" not in data  # 已拍平


def test_sse_content():
    data = json.loads(SSEEncoder.encode(text_content("m1", "你好"))[6:].strip())
    assert data["type"] == "TEXT_MESSAGE_CONTENT"
    assert data["delta"] == "你好"


def test_calculator():
    assert "20" in execute("calculator", {"expression": "(2+3)*4"})
    assert "失败" not in execute("calculator", {"expression": "2**10"})
    assert "失败" in execute("calculator", {"expression": "__import__('os')"})


def test_get_time():
    assert "当前时间" in execute("get_time", {})


def test_confirmation_flags():
    assert needs_confirmation("web_search") is True
    assert needs_confirmation("calculator") is False


def test_tools_openai_format():
    tools = tools_for_agent(["calculator"])
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "calculator"
    assert "expression" in tools[0]["function"]["parameters"]["properties"]


def test_rule_route():
    assert _rule_route("帮我写个 python 函数")["agent_id"] == "coder"
    assert _rule_route("计算 1+1 等于多少")["agent_id"] == "analyst"
    assert _rule_route("你好")["agent_id"] == "general"


def test_provider_keys_from_env():
    os.environ["DEEPSEEKAPIKEY"] = "test-key"
    assert PROVIDERS["deepseek"].api_key() == "test-key"
    del os.environ["DEEPSEEKAPIKEY"]
