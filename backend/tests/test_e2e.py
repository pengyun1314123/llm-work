"""端到端测试：用真实 API 走完整 SSE 流（需环境变量有 key）。
运行：pytest tests/test_e2e.py -q -s
"""
import json
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as app_module


def parse_sse(response):
    events = []
    for line in response.text.splitlines():
        if line.startswith("data: "):
            data = line[6:].strip()
            if data == "[DONE]":
                continue
            events.append(json.loads(data))
    return events


@pytest.fixture
def client():
    with TestClient(app_module.app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_agents(client):
    r = client.get("/api/agents")
    assert r.status_code == 200
    assert len(r.json()["agents"]) >= 4


def test_deepseek_model(client):
    r = client.post("/api/test-model", json={"provider": "deepseek"})
    assert r.status_code == 200
    assert r.json()["reply"].strip() != ""
    print(f"\n[deepseek] {r.json()['reply']}")


def test_zhipu_model(client):
    r = client.post("/api/test-model", json={"provider": "zhipu"})
    assert r.status_code == 200
    assert r.json()["reply"].strip() != ""
    print(f"[zhipu] {r.json()['reply']}")


def test_full_chat_stream(client):
    """完整对话：意图路由 → Agent 流式回复。"""
    with client.stream("POST", "/api/chat", json={"message": "你好，用一句话介绍你自己"}) as r:
        assert r.status_code == 200
        chunks = list(r.iter_text())

    events = []
    for chunk in chunks:
        for line in chunk.splitlines():
            if line.startswith("data: "):
                d = line[6:].strip()
                if d and d != "[DONE]":
                    events.append(json.loads(d))

    types = [e["type"] for e in events]
    assert "RUN_STARTED" in types
    assert "RUN_FINISHED" in types
    assert any(e["type"] == "CUSTOM" and e.get("name") == "intent" for e in events)
    text = "".join(e.get("delta", "") for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    assert text.strip() != ""
    intent = next(e["value"] for e in events if e.get("name") == "intent")
    print(f"\n[stream] intent={intent['agent_id']} ({intent['reason']})")
    print(f"[stream] reply={text[:120]}")
