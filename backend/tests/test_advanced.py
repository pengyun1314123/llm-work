"""进阶特性单元测试：A2UI / A2A / 鉴权 / 可观测 / MCP（不依赖真实 API）。"""
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from a2ui import validate_component, render_ui_tool_def
from a2a import card_document, delegate_tool_def
from auth import authenticate, issue_token, verify_token
from observability import Tracer, list_traces
from config import AGENTS


def test_a2ui_validate():
    raw = {"type": "card", "props": {"title": "T"}, "children": [
        {"type": "metric", "props": {"label": "x", "value": 1}},
        {"type": "evil", "props": {"x": 1}},  # 非法类型应降级为 text
    ]}
    out = validate_component(raw)
    assert out["type"] == "card"
    assert out["children"][0]["type"] == "metric"
    assert out["children"][1]["type"] == "text"  # 白名单降级


def test_a2ui_tool_def():
    d = render_ui_tool_def()
    assert d["function"]["name"] == "render_ui"
    assert "component" in d["function"]["parameters"]["properties"]


def test_a2a_cards():
    cards = card_document()
    assert len(cards) == len(AGENTS)
    assert cards["general"]["capabilities"]["delegate"] is True
    assert "skills" in cards["analyst"]


def test_a2a_delegate_tool():
    d = delegate_tool_def()
    assert d["function"]["name"] == "delegate_to_agent"
    assert "agent_id" in d["function"]["parameters"]["properties"]


def test_auth_roundtrip():
    u = authenticate("alice", "123456")
    assert u and u.id == "alice"
    assert authenticate("alice", "wrong-password") is None  # 密码错误拒绝
    assert authenticate("nobody", "x") is None              # 不存在用户拒绝
    tok = issue_token(u)
    back = verify_token(tok)
    assert back and back.id == "alice"
    assert verify_token("garbage") is None


def test_tracer():
    tr = Tracer()
    with tr.span("intent", q="test"):
        time.sleep(0.01)
    rec = tr.finish(status="OK", agent="general")
    assert rec["trace_id"] == tr.trace_id
    assert rec["span_count"] == 1
    assert rec["spans"][0]["name"] == "intent"
    assert rec["spans"][0]["duration_ms"] > 0
    listed = list_traces(5)
    assert any(t["trace_id"] == tr.trace_id for t in listed)


def test_agent_flags():
    assert AGENTS["general"].can_delegate is True
    assert AGENTS["analyst"].use_a2ui is True
    assert AGENTS["coder"].use_mcp is True
    assert AGENTS["writer"].preferred_provider == "zhipu"
