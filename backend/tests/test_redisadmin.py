"""Redis 管理页（redisadmin）单元测试：键查看/编辑/删除/TTL + Topic 状态 + 权限。

运行：pytest tests/test_redisadmin.py -q -p no:langsmith
Redis 在跑则走真实 Redis；没跑则自动验证内存降级路径（两套断言均兼容）。
"""
import json
import os
import sys
import time

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as app_module
from store import store


@pytest.fixture(scope="module")
def client():
    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture(scope="module")
def admin_headers(client):
    r = client.post("/api/login", json={"username": "admin", "password": "admin123"})
    assert r.status_code == 200
    return {"Authorization": "Bearer " + r.json()["token"]}


# ---- 权限 ----

def test_anonymous_401(client):
    assert client.get("/api/redisadmin/overview").status_code == 401
    assert client.get("/api/redisadmin/keys").status_code == 401
    assert client.get("/api/redisadmin/topics").status_code == 401


def test_non_admin_403(client):
    r = client.post("/api/login", json={"username": "alice", "password": "123456"})
    h = {"Authorization": "Bearer " + r.json()["token"]}
    assert client.get("/api/redisadmin/overview", headers=h).status_code == 403
    assert client.get("/api/redisadmin/keys", headers=h).status_code == 403


# ---- 前缀护栏 ----

def test_prefix_guard(client, admin_headers):
    # 不允许操作非 llmwork: 前缀的键（保护其他业务数据）
    r = client.put("/api/redisadmin/key", headers=admin_headers,
                   json={"key": "other:key", "value": "x"})
    assert r.status_code == 400
    r = client.get("/api/redisadmin/keys", headers=admin_headers, params={"pattern": "other:*"})
    assert r.status_code == 400


# ---- 键 CRUD（当前实际后端：redis 或内存降级均可）----

def test_key_crud(client, admin_headers):
    uid, tid = "admin", f"pytest-ra-{int(time.time()*1000)}"
    key = f"llmwork:thread:{uid}:{tid}"
    store.save_thread(uid, tid, [{"role": "user", "content": "redisadmin 测试"}], time.time())
    try:
        # 列表可见
        ks = client.get("/api/redisadmin/keys", headers=admin_headers,
                        params={"pattern": f"llmwork:thread:{uid}:*"}).json()
        assert any(k["key"] == key for k in ks["keys"])
        # 详情
        d = client.get("/api/redisadmin/key", headers=admin_headers, params={"key": key}).json()
        assert d["type"] == "string"
        assert "redisadmin 测试" in d["value"]
        # 编辑（string 整值替换）
        new_raw = json.dumps({"messages": [{"role": "user", "content": "已编辑"}],
                              "created_at": time.time()}, ensure_ascii=False)
        r = client.put("/api/redisadmin/key", headers=admin_headers,
                       json={"key": key, "value": new_raw})
        assert r.status_code == 200
        d2 = client.get("/api/redisadmin/key", headers=admin_headers, params={"key": key}).json()
        assert "已编辑" in d2["value"]
        # TTL 更新（Redis 模式生效；内存模式返回 note）
        r = client.post("/api/redisadmin/key/ttl", headers=admin_headers,
                        json={"key": key, "ttlSeconds": 3600})
        assert r.status_code == 200
        if store.backend == "redis":
            assert r.json()["ttl"] == 3600
        # 删除
        r = client.delete("/api/redisadmin/key", headers=admin_headers, params={"key": key})
        assert r.status_code == 200
        assert client.get("/api/redisadmin/key", headers=admin_headers,
                          params={"key": key}).status_code == 404
    finally:
        store.delete_thread(uid, tid)


# ---- 内存降级路径（临时把 store 切到内存模式）----

def test_memory_fallback(client, admin_headers):
    if store.backend != "redis":
        pytest.skip("当前已是内存模式，无需模拟")
    real_r = store._r
    store._r = None
    try:
        uid, tid = "bob", f"pytest-mem-{int(time.time()*1000)}"
        key = f"llmwork:thread:{uid}:{tid}"
        store.save_thread(uid, tid, [{"role": "user", "content": "内存兜底"}], time.time())
        # 概览：backend=memory
        ov = client.get("/api/redisadmin/overview", headers=admin_headers).json()
        assert ov["backend"] == "memory"
        # 键列表含内存数据
        ks = client.get("/api/redisadmin/keys", headers=admin_headers,
                        params={"pattern": f"llmwork:thread:{uid}:*"}).json()
        assert any(k["key"] == key for k in ks["keys"])
        # 详情 + 编辑（可解析 JSON 的 string 回写为对象，保证 store.get_thread 兼容）
        d = client.get("/api/redisadmin/key", headers=admin_headers, params={"key": key}).json()
        assert "内存兜底" in d["value"]
        new_raw = json.dumps({"messages": [{"role": "user", "content": "内存已编辑"}],
                              "created_at": time.time()}, ensure_ascii=False)
        r = client.put("/api/redisadmin/key", headers=admin_headers,
                       json={"key": key, "value": new_raw})
        assert r.status_code == 200
        back = store.get_thread(uid, tid)
        assert back and back["messages"][0]["content"] == "内存已编辑"
        # 删除
        r = client.delete("/api/redisadmin/key", headers=admin_headers, params={"key": key})
        assert r.status_code == 200
        assert store.get_thread(uid, tid) is None
    finally:
        store._r = real_r


# ---- 概览结构 ----

def test_overview_shape(client, admin_headers):
    ov = client.get("/api/redisadmin/overview", headers=admin_headers).json()
    assert ov["backend"] in ("redis", "memory")
    assert "totalKeys" in ov and "families" in ov
    if ov["backend"] == "redis":
        assert ov["redis"]["version"]  # Redis INFO server
    for f in ov["families"]:
        assert set(f) == {"family", "count", "sizeBytes"}


# ---- Topic 状态 ----

def test_topics_shape(client, admin_headers):
    t = client.get("/api/redisadmin/topics", headers=admin_headers).json()
    # 只登记我们使用的 topic
    assert len(t["topics"]) == 1
    topic = t["topics"][0]
    assert topic["name"] == "llmwork:notify:{uid}"
    assert topic["match"] == "llmwork:notify:*"
    # 生产者 / 消费者登记齐全
    assert len(topic["producers"]) >= 3          # chat 后台 / 工作流 / 启动恢复
    assert len(topic["producersExtra"]) >= 1     # 定时任务（直连 PushBus）
    assert len(topic["consumers"]) >= 2          # MQ 桥接 / SSE
    assert "patterns" in t and t["patterns"] == ["llmwork:notify:*"]


def test_topics_notify_observed(client, admin_headers):
    """发一条真实通知 → 生产侧日志与计数器可见。"""
    before = client.get("/api/redisadmin/topics", headers=admin_headers).json()["notifyStats"]
    store.notify("admin", {"type": "task_finished", "kind": "pytest", "runId": "ra-test"})
    time.sleep(0.3)
    t = client.get("/api/redisadmin/topics", headers=admin_headers).json()
    after = t["notifyStats"]
    assert after["published"] == before["published"] + 1
    msgs = t["recentMessages"]
    assert msgs and msgs[0]["type"] == "task_finished"
    assert msgs[0]["channel"] == "llmwork:notify:admin"
    assert msgs[0]["via"] in ("redis", "bus")
    if store.backend == "redis":
        assert msgs[0]["via"] == "redis"  # Redis 在跑时走 MQ
        assert t["live"]["numPat"] >= 1   # 桥接线程的 psubscribe 已注册
