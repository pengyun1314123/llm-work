"""会话摘要 / 经历记忆单元测试（mock LLM，不联网）。

运行：pytest tests/test_summary.py -q -p no:langsmith
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import summary as summary_mod


def _sample_messages(n=5):
    msgs = []
    topics = ["华科里面哪里值得逛", "通识教育课能旁听吗", "推荐历史通识课时间地点", "听讲座吧"]
    for i in range(n):
        msgs.append({"role": "user", "content": topics[i % len(topics)]})
        msgs.append({"role": "assistant", "content": "这是第 %d 段关于校园与通识课的答复" % i})
    return msgs


# ---- 降级摘要 ----

def test_fallback_summary():
    s = summary_mod.fallback_summary(_sample_messages(3))
    assert "华科" in s and "通识" in s
    assert summary_mod.fallback_summary([]) == ""
    assert summary_mod.fallback_summary([{"role": "assistant", "content": "hi"}]) == ""


def test_fallback_truncates():
    msgs = [{"role": "user", "content": "很长的一段话" * 20}]
    s = summary_mod.fallback_summary(msgs)
    assert len(s) <= summary_mod.MAX_SUMMARY_CHARS + 1


# ---- 模型生成与降级 ----

def test_generate_summary_model(monkeypatch):
    async def _ok(*a, **kw):
        return {"content": "  聊了华科校园游览与通识课旁听，询问历史类通识课时间地点。  "}
    monkeypatch.setattr(summary_mod, "chat_once", _ok)
    s = asyncio.run(summary_mod.generate_summary(_sample_messages(5)))
    assert s == "聊了华科校园游览与通识课旁听，询问历史类通识课时间地点"


def test_generate_summary_strips_prefix(monkeypatch):
    async def _ok(*a, **kw):
        return {"content": "摘要：聊了华科校园与通识课。"}
    monkeypatch.setattr(summary_mod, "chat_once", _ok)
    s = asyncio.run(summary_mod.generate_summary(_sample_messages(2)))
    assert s.startswith("聊了华科") and "摘要" not in s


def test_generate_summary_fallback_on_error(monkeypatch):
    async def _boom(*a, **kw):
        raise RuntimeError("LLM down")
    monkeypatch.setattr(summary_mod, "chat_once", _boom)
    s = asyncio.run(summary_mod.generate_summary(_sample_messages(2)))
    assert "华科" in s


def test_generate_summary_empty():
    assert asyncio.run(summary_mod.generate_summary([])) == ""


# ---- 跨会话相关度筛选 ----

def test_relevance_and_match():
    items = [
        {"threadId": "t1", "summary": "聊了华科校园游览与通识课旁听，询问历史类通识课时间地点", "createdAt": 1},
        {"threadId": "t2", "summary": "讨论了 Python 异步爬虫并发控制与代理池", "createdAt": 2},
        {"threadId": "t3", "summary": "", "createdAt": 3},
    ]
    assert summary_mod.relevance("华科通识课", items[0]["summary"]) > 0
    assert summary_mod.relevance("华科通识课", items[1]["summary"]) == 0
    matched = summary_mod.match_summaries("华科通识课", items)
    assert len(matched) == 1 and matched[0]["threadId"] == "t1"


def test_match_irrelevant_returns_empty():
    items = [{"threadId": "t1", "summary": "讨论了 Python 异步爬虫并发控制与代理池"}]
    assert summary_mod.match_summaries("今天天气不错", items) == []


# ---- 接口：幂等与只生成一次 ----

def _headers(client, username="alice", password="123456"):
    r = client.post("/api/login", json={"username": username, "password": password})
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_summary_endpoint_idempotent(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module

    calls = {"n": 0}

    async def _ok(*a, **kw):
        calls["n"] += 1
        return {"content": "聊了华科校园游览与通识课旁听"}

    monkeypatch.setattr(summary_mod, "chat_once", _ok)
    with TestClient(app_module.app) as client:
        h = _headers(client)
        tid = "thread-summary-test-1"
        key = app_module.scoped_thread_id("alice", tid)
        app_module._threads._cache[key] = app_module.Thread(
            id=key, messages=_sample_messages(5), summary="",
        )
        r1 = client.post(f"/api/threads/{tid}/summary", headers=h)
        assert r1.status_code == 200
        assert r1.json()["summary"] == "聊了华科校园游览与通识课旁听"
        # 第二次调用幂等，不再调模型
        r2 = client.post(f"/api/threads/{tid}/summary", headers=h)
        assert r2.json()["summary"] == r1.json()["summary"]
        assert calls["n"] == 1
        # 列表与详情都带 summary
        lst = client.get("/api/threads", headers=h).json()["threads"]
        assert any(t["id"] == tid and t["summary"] == "聊了华科校园游览与通识课旁听" for t in lst)
        det = client.get(f"/api/threads/{tid}", headers=h).json()
        assert det["summary"] == "聊了华科校园游览与通识课旁听"
        app_module._threads._cache.pop(key, None)


def test_summary_endpoint_isolated_by_user(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module

    async def _ok(*a, **kw):
        return {"content": "Alice 的华科通识课话题"}

    monkeypatch.setattr(summary_mod, "chat_once", _ok)
    with TestClient(app_module.app) as client:
        h = _headers(client)
        tid = "thread-summary-test-iso"
        key = app_module.scoped_thread_id("alice", tid)
        app_module._threads._cache[key] = app_module.Thread(
            id=key, messages=_sample_messages(5), summary="",
        )
        hb = _headers(client, "bob", "123456")
        # bob 不能给 alice 的会话生成摘要
        assert client.post(f"/api/threads/{tid}/summary", headers=hb).status_code == 404
        # 匿名不可访问
        assert client.post(f"/api/threads/{tid}/summary").status_code in (401, 403, 404)
        app_module._threads._cache.pop(key, None)
