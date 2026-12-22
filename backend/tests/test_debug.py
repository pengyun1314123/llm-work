"""调试页长期记忆删除接口测试（mock Qdrant，不触碰真实记忆库）。

运行：pytest tests/test_debug.py -q -p no:langsmith
"""
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as app_module
import memory as memory_mod


class _Point:
    def __init__(self, pid, user_id, text):
        self.id = pid
        self.payload = {"user_id": user_id, "data": text, "score": 0.8}


@pytest.fixture
def fake_qdrant(monkeypatch):
    pts = {
        "p-alice-1": _Point("p-alice-1", "alice", "Alice 喜欢蓝色"),
        "p-bob-1": _Point("p-bob-1", "bob", "Bob 是后端工程师"),
    }
    deleted = []

    class _Client:
        def delete(self, collection_name, points_selector):
            deleted.extend(points_selector)

    client = _Client()
    monkeypatch.setattr(memory_mod, "_qdrant", lambda: client)
    monkeypatch.setattr(memory_mod, "_collection", lambda: "llmwork_mem")
    monkeypatch.setattr(
        memory_mod, "_scroll_points",
        lambda uid: [p for p in pts.values() if p.payload["user_id"] == uid],
    )
    return deleted


@pytest.fixture
def client():
    return TestClient(app_module.app)


def _headers(client, username, password):
    r = client.post("/api/login", json={"username": username, "password": password})
    assert r.status_code == 200
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_delete_requires_login(client, fake_qdrant):
    assert client.delete("/api/debug/memory/p-alice-1").status_code == 401


def test_delete_own_fact(client, fake_qdrant):
    h = _headers(client, "alice", "123456")
    r = client.delete("/api/debug/memory/p-alice-1", headers=h)
    assert r.status_code == 200
    assert r.json()["deleted"] == "p-alice-1"
    assert fake_qdrant == ["p-alice-1"]


def test_delete_other_user_fact_denied(client, fake_qdrant):
    h = _headers(client, "alice", "123456")
    r = client.delete("/api/debug/memory/p-bob-1", headers=h)
    assert r.status_code == 404
    assert fake_qdrant == []


def test_delete_missing_fact(client, fake_qdrant):
    h = _headers(client, "alice", "123456")
    assert client.delete("/api/debug/memory/not-exist", headers=h).status_code == 404
