"""RAG 调用治理单元测试（阈值 / 门控 / 提示词 / 意图路由去历史，全部 mock 不联网）。

运行：pytest tests/test_rag_governance.py -q -p no:langsmith
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rag
import intent


class _Point:
    def __init__(self, score, text, title, uid="alice"):
        self.score = score
        self.payload = {"user_id": uid, "text": text, "title": title}


class _Resp:
    def __init__(self, points):
        self.points = points


# ---- 1) 相关度阈值：低分噪声必须被丢弃 ----

def test_search_filters_low_score(monkeypatch):
    monkeypatch.setattr(rag, "embed", lambda texts: [[0.1] * rag._DIM for _ in texts])
    monkeypatch.setattr(rag, "_ensure_collection", lambda uid: None)
    monkeypatch.setattr(rag, "get_client", lambda: _FakeClient([
        _Point(0.24, "噪声-项目台账", "项目台账"),
        _Point(0.23, "噪声-论文", "cosmos.md"),
        _Point(0.82, "命中-项目Alpha", "项目台账"),
        _Point(0.55, "命中-负责人", "项目台账"),
    ]))
    hits = rag.search("alice", "项目 Alpha 的负责人是谁")
    assert len(hits) == 2
    assert all(h["score"] >= rag.MIN_RAG_SCORE for h in hits)
    assert hits[0]["title"] == "项目台账" and "项目Alpha" in hits[0]["text"]


def test_search_all_noise_returns_empty(monkeypatch):
    monkeypatch.setattr(rag, "embed", lambda texts: [[0.1] * rag._DIM for _ in texts])
    monkeypatch.setattr(rag, "_ensure_collection", lambda uid: None)
    monkeypatch.setattr(rag, "get_client", lambda: _FakeClient([
        _Point(0.24, "噪声1", "cosmos.md"),
        _Point(0.21, "噪声2", "项目台账"),
    ]))
    assert rag.search("alice", "如何用100元赚1000元") == []


class _FakeClient:
    def __init__(self, points):
        self._points = points

    def query_points(self, **kw):
        return _Resp(self._points)


# ---- 2) RAG 门控 ----

def test_should_retrieve_empty_kb(monkeypatch):
    monkeypatch.setattr(rag, "list_titles", lambda uid: {"count": 0, "titles": {}})
    monkeypatch.setattr(rag, "bound_kb_ids", lambda uid: [])
    r = rag.should_retrieve("alice", "如何用100元赚1000元")
    assert r["enabled"] is False and r["reason"] == "知识库为空"


def test_should_retrieve_local_hit(monkeypatch):
    monkeypatch.setattr(rag, "list_titles", lambda uid: {"count": 31, "titles": {"台账": 1}})
    monkeypatch.setattr(rag, "bound_kb_ids", lambda uid: [])
    monkeypatch.setattr(rag, "search", lambda uid, q, top_k=4: [{"score": 0.78, "text": "x", "title": "台账"}])
    r = rag.should_retrieve("alice", "项目 Alpha 的负责人是谁")
    assert r["enabled"] is True and r["reason"] == "本地命中" and r["topScore"] == 0.78


def test_should_retrieve_irrelevant(monkeypatch):
    monkeypatch.setattr(rag, "list_titles", lambda uid: {"count": 31, "titles": {"cosmos.md": 30}})
    monkeypatch.setattr(rag, "bound_kb_ids", lambda uid: [])
    monkeypatch.setattr(rag, "search", lambda uid, q, top_k=4: [])
    r = rag.should_retrieve("alice", "如何用100元赚1000元")
    assert r["enabled"] is False and r["reason"] == "与知识库主题不相关"


def test_should_retrieve_remote_bound(monkeypatch):
    monkeypatch.setattr(rag, "list_titles", lambda uid: {"count": 0, "titles": {}})
    monkeypatch.setattr(rag, "bound_kb_ids", lambda uid: [{"id": "1", "name": "汽车种类"}])
    r = rag.should_retrieve("alice", "有哪些比亚迪车型")
    assert r["enabled"] is True and r["reason"] == "已绑定远端知识库"


# ---- 3) 工具描述去强诱导 ----

def test_tool_def_no_forced_wording():
    desc = rag.rag_search_tool_def()["function"]["description"]
    assert "必须" not in desc
    assert "常识问题" not in desc or "不要" in desc
    assert "仅当" in desc


# ---- 4) 意图路由只传当前消息（不混入历史） ----

def test_route_ignores_history(monkeypatch):
    seen = {}

    async def _ok(provider, msgs, **kw):
        seen["msgs"] = msgs
        return {"content": '{"agent_id":"general","confidence":0.9,"reason":"日常闲聊"}'}

    monkeypatch.setattr(intent, "chat_once", _ok)
    history = [{"role": "user", "content": "如何用100元赚1000元"},
               {"role": "assistant", "content": "理财方案略"}]
    res = asyncio.run(intent.route("我在武汉，在华中科技大学旁边", history))
    assert res["agent_id"] == "general"
    # 只有 system 一条，绝不含历史消息
    assert len(seen["msgs"]) == 1
    assert seen["msgs"][0]["role"] == "system"
