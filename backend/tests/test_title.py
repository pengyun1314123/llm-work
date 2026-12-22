"""会话标题自动生成单元测试（mock LLM，不触碰真实模型）。

运行：pytest tests/test_title.py -q -p no:langsmith
"""
import asyncio
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as app_module
import title as title_mod


def _sample_messages(n=5):
    msgs = []
    for i in range(n):
        msgs.append({"role": "user", "content": f"用户问题{i}: 帮我写一个 Python 爬虫脚本"})
        msgs.append({"role": "assistant", "content": f"好的，这是第{i}个爬虫示例" * 20})
    return msgs


# ---- 标题总结与降级 ----

def test_fallback_title():
    msgs = _sample_messages(1)
    assert "Python 爬虫" in title_mod.fallback_title(msgs)
    assert title_mod.fallback_title([]) == "新对话"
    assert title_mod.fallback_title([{"role": "assistant", "content": "hi"}]) == "新对话"


def test_fallback_truncates_long():
    long = "这是一个非常非常长的问题标题用于测试截断逻辑" * 4
    t = title_mod.fallback_title([{"role": "user", "content": long}])
    assert len(t) <= title_mod.MAX_TITLE_CHARS + 1
    assert t.endswith("…")


def test_generate_title_model(monkeypatch):
    async def _ok(*a, **kw):
        return {"content": "「Python 爬虫实现」。"}
    monkeypatch.setattr(title_mod, "chat_once", _ok)
    t = asyncio.run(title_mod.generate_title(_sample_messages(2)))
    assert t == "Python 爬虫实现"


def test_generate_title_fallback_on_error(monkeypatch):
    async def _boom(*a, **kw):
        raise RuntimeError("LLM down")
    monkeypatch.setattr(title_mod, "chat_once", _boom)
    t = asyncio.run(title_mod.generate_title(_sample_messages(1)))
    assert "Python 爬虫" in t


# ---- 只改一次 + 触发条件 ----

@pytest.fixture
def client():
    return TestClient(app_module.app)


def _headers(client, username="alice", password="123456"):
    r = client.post("/api/login", json={"username": username, "password": password})
    assert r.status_code == 200
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_title_generated_once_and_listed(client, monkeypatch):
    calls = {"n": 0}

    async def _ok(*a, **kw):
        calls["n"] += 1
        return {"content": "Python 异步爬虫方案"}

    monkeypatch.setattr(title_mod, "chat_once", _ok)
    h = _headers(client)
    tid = "thread-title-test-1"
    key = app_module.scoped_thread_id("alice", tid)
    app_module._threads._cache[key] = app_module.Thread(id=key, messages=_sample_messages(5))

    # 首次触发生成标题
    r = client.post(f"/api/threads/{tid}/title", headers=h)
    assert r.status_code == 200
    assert r.json()["title"] == "Python 异步爬虫方案"
    assert calls["n"] == 1

    # 再次触发：只改一次，不重复调用模型
    r2 = client.post(f"/api/threads/{tid}/title", headers=h)
    assert r2.status_code == 200
    assert r2.json()["title"] == "Python 异步爬虫方案"
    assert calls["n"] == 1

    # 列表与详情均返回标题
    lst = client.get("/api/threads", headers=h).json()["threads"]
    item = next(x for x in lst if x["id"] == tid)
    assert item["title"] == "Python 异步爬虫方案"
    assert client.get(f"/api/threads/{tid}", headers=h).json()["title"] == "Python 异步爬虫方案"

    app_module._threads._cache.pop(key, None)


def test_title_isolated_by_user(client, monkeypatch):
    async def _ok(*a, **kw):
        return {"content": "Alice 的爬虫话题"}
    monkeypatch.setattr(title_mod, "chat_once", _ok)
    h = _headers(client)
    tid = "thread-title-test-2"
    key = app_module.scoped_thread_id("alice", tid)
    app_module._threads._cache[key] = app_module.Thread(id=key, messages=_sample_messages(2))

    # bob 不能给 alice 的会话生成标题
    hb = _headers(client, "bob", "123456")
    assert client.post(f"/api/threads/{tid}/title", headers=hb).status_code == 404

    app_module._threads._cache.pop(key, None)


def test_title_rounds_threshold():
    assert title_mod.TITLE_ROUNDS == 5
