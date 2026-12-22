"""长期记忆准入与冲突治理单元测试（mock Qdrant / LLM，不触碰真实记忆库）。

运行：pytest tests/test_memory_governance.py -q -p no:langsmith
"""
import asyncio
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import memory as memory_mod


class _Point:
    def __init__(self, pid, user_id, text, payload=None):
        self.id = pid
        self.payload = {
            "user_id": user_id, "data": text, "score": 0.8,
            "confidence": 0.9, "superseded": False,
            **(payload or {}),
        }


@pytest.fixture
def fake_store(monkeypatch):
    pts = [
        _Point("p1", "alice", "Alice 位于北京"),
        _Point("p2", "alice", "Alice 喜欢蓝色", {"confidence": 0.3}),
        _Point("p3", "alice", "Alice 曾住上海", {"superseded": True}),
        _Point("p4", "bob", "Bob 是后端工程师"),
    ]
    calls = {"set_payload": [], "reinforce": []}

    class _Client:
        def set_payload(self, collection_name, payload, points):
            calls["set_payload"].append((payload, list(points)))
            for p in pts:
                if p.id in points:
                    p.payload.update(payload)

    monkeypatch.setattr(memory_mod, "_qdrant", lambda: _Client())
    monkeypatch.setattr(memory_mod, "_collection", lambda: "llmwork_mem")
    monkeypatch.setattr(
        memory_mod, "_scroll_points",
        lambda uid: [p for p in pts if p.payload["user_id"] == uid],
    )
    monkeypatch.setattr(memory_mod, "reinforce", lambda uid, ids: calls["reinforce"].append((uid, list(ids))))
    return pts, calls


# ---- 规则闸门 ----

@pytest.mark.parametrize("msg", [
    "假如我叫王小明，记住这个",
    "开玩笑的，我其实住在火星，记住",
    "我们来角色扮演，假设你是我的助理",
    "测试一下记忆能不能记住我叫王小明",
    "我不确定我是不是住在杭州",
])
def test_rule_gate_rejects_non_fact(msg):
    assert not memory_mod.is_fact_like(msg)
    assert not memory_mod.is_worth_memorizing(msg, "这是一段足够长的助理回复内容" * 5)


def test_rule_gate_keeps_real_fact():
    assert memory_mod.is_fact_like("我叫王小明，在杭州做后端开发")
    assert memory_mod.is_worth_memorizing("记住我最喜欢的颜色是蓝色", "好的，已记下")


# ---- LLM 准入裁决 ----

def test_judge_fail_closed_when_llm_down(monkeypatch, fake_store):
    async def _boom(*a, **kw):
        raise RuntimeError("LLM unavailable")
    monkeypatch.setattr("gateway.chat_once", _boom)
    v = asyncio.run(memory_mod.judge_candidate("alice", "我叫王小明"))
    assert v["eligible"] is False
    assert v["conflict"] is False


def test_judge_confidence_threshold_and_conflict_ids(monkeypatch, fake_store):
    out = {"eligible": True, "confidence": 0.55, "category": "identity",
           "conflict": True, "conflict_ids": ["p1", "p4", "not-exist"], "correction": False}
    async def _ok(*a, **kw):
        return {"content": "```json\n" + json.dumps(out, ensure_ascii=False) + "\n```"}
    monkeypatch.setattr("gateway.chat_once", _ok)
    v = asyncio.run(memory_mod.judge_candidate("alice", "我叫王小明"))
    assert v["eligible"] is False  # 0.55 < MIN_FACT_CONFIDENCE
    assert v["conflict_ids"] == ["p1"]  # 只保留归属用户的合法 id


def test_judge_accepts_high_confidence(monkeypatch, fake_store):
    out = {"eligible": True, "confidence": 0.92, "category": "preference",
           "conflict": False, "conflict_ids": [], "correction": False}
    async def _ok(*a, **kw):
        return {"content": json.dumps(out)}
    monkeypatch.setattr("gateway.chat_once", _ok)
    v = asyncio.run(memory_mod.judge_candidate("alice", "我偏好简洁的中文回答"))
    assert v["eligible"] is True
    assert v["confidence"] == 0.92


# ---- 冲突标记 / 注入筛选 ----

def test_mark_superseded_only_owned(fake_store):
    pts, calls = fake_store
    assert memory_mod.mark_superseded("alice", ["p1", "p4"]) == 1
    assert pts[0].payload["superseded"] is True
    assert pts[3].payload["superseded"] is False
    assert calls["set_payload"][0][1] == ["p1"]


def test_search_facts_filters_superseded_and_low_confidence(monkeypatch, fake_store):
    pts, calls = fake_store
    class _Mem:
        def search(self, query, filters=None, top_k=5):
            return {"results": [
                {"id": p.id, "memory": p.payload["data"], "user_id": p.payload["user_id"]}
                for p in pts[:3]
            ]}
    monkeypatch.setattr(memory_mod, "get_memory", lambda: _Mem())
    got = memory_mod.search_facts("alice", "Alice", top_k=5)
    assert got == ["Alice 位于北京"]  # p2 低置信、p3 已取代均被过滤
    assert calls["reinforce"] == [("alice", ["p1"])]  # 只强化入选条目


# ---- 待澄清提示 ----

def test_pending_clarification(tmp_path=None):
    memory_mod.clear_pending("alice")
    assert memory_mod.pending_clarification("alice") is None
    memory_mod.set_pending("alice", {"old_fact": "Alice 位于北京", "new_fact": "我住在杭州"})
    text = memory_mod.pending_clarification("alice")
    assert "待确认的记忆冲突" in text and "Alice 位于北京" in text and "我住在杭州" in text
    memory_mod.clear_pending("alice")
    assert memory_mod.pending_clarification("alice") is None
