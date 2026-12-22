"""分层记忆（L0/L1/L2/L3）单元测试：mock 向量与 Qdrant，不联网、不碰真实数据。

运行：pytest tests/test_episodic.py -q -p no:langsmith
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import episodic
from store import Store


def _mem_store(db_path=":memory:"):
    """连不上的 Redis → 内存降级；SQLite 用内存库，测试互不污染。"""
    return Store(url="redis://127.0.0.1:1", db_path=db_path)


def setup_function():
    episodic.store = _mem_store()
    episodic._embed_one = lambda text: None  # 默认走纯关键词通道，避免联网/Qdrant 锁


def _add(uid, tid, summary, title="", created_at=None, level=episodic.LEVEL_L1, **kw):
    return episodic.add_episode(
        uid, thread_id=tid, title=title, summary=summary,
        level=level, created_at=created_at, **kw,
    )


# ---- L1 写入与幂等 ----

def test_add_and_idempotent():
    ep = _add("alice", "t1", "聊了华科校园游览与通识课旁听")
    assert ep["level"] == "L1" and ep["threadId"] == "t1"
    again = _add("alice", "t1", "不同文本不应覆盖")
    assert again["id"] == ep["id"] and again["summary"] == ep["summary"]
    assert len(episodic.list_episodes("alice", "L1")) == 1


def test_empty_summary_rejected():
    assert episodic.add_episode("alice", thread_id="t1", title="", summary="   ") == {}


def test_user_isolation():
    _add("alice", "t1", "Alice 的华科通识课")
    _add("bob", "t1", "Bob 的爬虫并发")
    assert len(episodic.list_episodes("alice")) == 1
    assert len(episodic.list_episodes("bob")) == 1
    assert episodic.list_episodes("alice")[0]["summary"].startswith("Alice")
    # bob 不能删 alice 的 episode
    eid = episodic.list_episodes("alice")[0]["id"]
    assert episodic.delete_episode("bob", eid) is False
    assert len(episodic.list_episodes("alice")) == 1


# ---- 混合检索：关键词通道 + RRF + 时效 + 预算 ----

def test_retrieve_keyword_channel():
    _add("alice", "t1", "聊了华科校园游览与通识课旁听，询问历史类通识课时间地点")
    _add("alice", "t2", "讨论了 Python 异步爬虫并发控制与代理池")
    hits = episodic.retrieve("alice", "华科通识课时间地点")
    assert len(hits) == 1
    assert hits[0]["threadId"] == "t1"
    assert hits[0]["keywordScore"] >= episodic.MIN_KEYWORD_SCORE
    assert hits[0]["rankScore"] > 0


def test_retrieve_exclude_thread():
    _add("alice", "t1", "聊了华科校园游览与通识课旁听")
    assert episodic.retrieve("alice", "华科通识课", exclude_thread="t1") == []


def test_retrieve_irrelevant_returns_empty():
    _add("alice", "t1", "讨论了 Python 异步爬虫并发控制与代理池")
    assert episodic.retrieve("alice", "今天天气不错") == []


def test_retrieve_time_decay():
    now = time.time()
    _add("alice", "old", "聊了华科校园游览", created_at=now - 30 * 86400)
    _add("alice", "new", "聊了华科校园游览", created_at=now)
    hits = episodic.retrieve("alice", "华科校园游览")
    assert hits[0]["threadId"] == "new"


def test_retrieve_char_budget():
    long_text = "华科校园游览" * 40
    _add("alice", "t1", long_text)
    _add("alice", "t2", "华科校园游览与通识课")
    hits = episodic.retrieve("alice", "华科校园游览")
    assert sum(len(h["summary"]) for h in hits) <= episodic.MAX_INJECT_CHARS


def test_vector_channel_and_rrf(monkeypatch):
    """向量通道命中 + 关键词命中，RRF 融合两路排名。"""
    ep1 = _add("alice", "t1", "聊了华科校园游览与通识课旁听")
    _add("alice", "t2", "讨论了 Python 异步爬虫并发控制")
    monkeypatch.setattr(episodic, "_embed_one", lambda text: [0.1] * rag_dim())

    class _P:
        def __init__(self, eid, score):
            self.id = episodic._point_id(eid)
            self.score = score
            self.payload = {"user_id": "alice", "episode_id": eid}

    class _Client:
        def collection_exists(self, name):
            return True
        def query_points(self, **kw):
            class R: pass
            r = R()
            r.points = [_P(ep1["id"], 0.82)]  # 向量通道命中 ep1
            return r
    monkeypatch.setattr(episodic.rag, "get_client", lambda: _Client())
    hits = episodic.retrieve("alice", "华科通识课")
    assert len(hits) == 1 and hits[0]["threadId"] == "t1"
    assert hits[0]["vectorScore"] == 0.82


def rag_dim():
    import rag
    return rag._DIM


def test_vector_failure_degrades_to_keyword(monkeypatch):
    _add("alice", "t1", "聊了华科校园游览与通识课旁听")
    monkeypatch.setattr(episodic, "_embed_one", lambda text: None)
    hits = episodic.retrieve("alice", "华科通识课")
    assert len(hits) == 1 and hits[0]["vectorScore"] is None


# ---- L2 主题聚合 ----

def test_consolidate_creates_l2():
    _add("alice", "t1", "聊了华科校园游览与通识课旁听")
    _add("alice", "t2", "聊了华科校园游览与通识课旁听，问历史课时间")
    res = episodic.consolidate("alice")
    assert res["created"] == 1 and res["themes"] == 1
    l2 = episodic.list_episodes("alice", "L2")
    assert len(l2) == 1 and len(l2[0]["memberIds"]) == 2
    # 幂等：再次聚合不新增
    res2 = episodic.consolidate("alice")
    assert res2["created"] == 0 and res2["themes"] == 1


def test_consolidate_skips_single_l1():
    _add("alice", "t1", "聊了华科校园")
    _add("alice", "t2", "讨论了 Python 异步爬虫并发控制与代理池")
    res = episodic.consolidate("alice")
    assert res["created"] == 0 and res["themes"] == 0


def test_consolidate_cleans_stale_l2():
    a = _add("alice", "t1", "聊了华科校园游览与通识课旁听")
    b = _add("alice", "t2", "聊了华科校园游览与通识课旁听，问历史课时间")
    episodic.consolidate("alice")
    assert len(episodic.list_episodes("alice", "L2")) == 1
    episodic.delete_episode("alice", b["id"])  # 成员失效
    episodic.consolidate("alice")
    assert len(episodic.list_episodes("alice", "L2")) == 0


# ---- 删除与统计 ----

def test_delete_episode():
    ep = _add("alice", "t1", "聊了华科校园游览")
    assert episodic.delete_episode("alice", ep["id"]) is True
    assert episodic.delete_episode("alice", ep["id"]) is False
    assert episodic.list_episodes("alice") == []


def test_stats():
    _add("alice", "t1", "聊了华科校园")
    st = episodic.stats("alice")
    assert st["l1Count"] == 1 and st["l2Count"] == 0
    assert set(st["levels"]) == {"L0", "L1", "L2", "L3"}
    assert "RRF" in st["retrieval"]["fusion"]


# ---- SQLite 事实源 / FTS5 / 迁移 ----

def _tmp_db():
    import tempfile
    return os.path.join(tempfile.mkdtemp(prefix="epi-test-"), "ep.db")


def test_sqlite_persistence_survives_restart():
    """episode 写 SQLite 事实源：换新 Store 实例（模拟重启）后仍可读，不随 Redis TTL 消失。"""
    db = _tmp_db()
    episodic.store = _mem_store(db_path=db)
    ep = _add("alice", "t1", "聊了华科校园游览与通识课旁听")
    # 新实例 = 模拟进程重启（Redis 依旧连不上，但 SQLite 文件还在）
    episodic.store = _mem_store(db_path=db)
    got = episodic.store.get_episode("alice", ep["id"])
    assert got and got["summary"] == ep["summary"]
    assert len(episodic.list_episodes("alice")) == 1
    # 删除同样落 SQLite
    assert episodic.delete_episode("alice", ep["id"]) is True
    episodic.store = _mem_store(db_path=db)
    assert episodic.list_episodes("alice") == []


def test_fts_trigram_chinese():
    """FTS5 trigram 中文子串匹配：能补齐 bigram 相关度可能漏掉的候选。"""
    _add("alice", "t1", "聊了华科校园游览与通识课旁听，询问历史类通识课时间地点")
    _add("alice", "t2", "讨论了 Python 异步爬虫并发控制与代理池")
    hits = episodic.store.search_episodes_fts("alice", "通识课时间地点")
    assert len(hits) == 1 and hits[0]["threadId"] == "t1"
    # 用户隔离：bob 搜不到 alice 的
    assert episodic.store.search_episodes_fts("bob", "通识课") == []
    # 过短查询（<3 字符）不触发 FTS，返回空
    assert episodic.store.search_episodes_fts("alice", "课") == []


def test_redis_migration_backfill():
    """旧版仅存 Redis 的 episode → 新 Store 初始化时一次性回填 SQLite（幂等）。"""
    import json as _json
    db = _tmp_db()
    legacy = {"id": "e-legacy", "userId": "alice", "threadId": "t0", "title": "",
              "summary": "旧版 Redis 里的华科通识课摘要", "level": "L1",
              "source": "session_summary", "createdAt": time.time() - 100}

    class FakeRedis:
        def scan_iter(self, match=None):
            yield "llmwork:episode:alice:e-legacy"
        def get(self, key):
            return _json.dumps(legacy, ensure_ascii=False)

    s = _mem_store(db_path=db)
    # 直接对已初始化的实例执行迁移（用假 Redis 客户端）
    s._r = FakeRedis()
    assert s._migrate_redis_episodes() == 1
    assert len(s.list_episodes("alice")) == 1
    # 幂等：重复迁移不新增
    assert s._migrate_redis_episodes() == 0
    episodic.store = s
    assert len(episodic.list_episodes("alice", "L1")) == 1


# ---- 接口：管理 / 隔离 / 聚合 ----

def _headers(client, username="alice", password="123456"):
    r = client.post("/api/login", json={"username": username, "password": password})
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_episodes_api_crud(monkeypatch):
    from fastapi.testclient import TestClient
    import app as app_module

    with TestClient(app_module.app) as client:
        h = _headers(client)
        # 匿名落到 anonymous 隔离空间（与 /api/threads 一致），看不到 alice 数据
        anon = client.get("/api/episodes").json()
        assert anon["userId"] == "anonymous"
        # 读列表（初始为空也不报错）
        r = client.get("/api/episodes", headers=h)
        assert r.status_code == 200 and "stats" in r.json() and "items" in r.json()
        # 手动写一条 L1（用内存 store 隔离，避免污染真实 Redis）
        real_store = episodic.store
        episodic.store = _mem_store()
        try:
            ep = episodic.add_episode("alice", thread_id="api-t1", title="", summary="聊了华科校园游览与通识课旁听")
            eid = ep["id"]
            data = client.get("/api/episodes", headers=h).json()
            assert any(x["id"] == eid for x in data["items"])
            # bob 不能删 alice 的
            hb = _headers(client, "bob", "123456")
            assert client.delete("/api/episodes/" + eid, headers=hb).status_code == 404
            # 聚合
            r = client.post("/api/episodes/consolidate", headers=h)
            assert r.status_code == 200
            # 删除
            assert client.delete("/api/episodes/" + eid, headers=h).status_code == 200
            assert client.delete("/api/episodes/" + eid, headers=h).status_code == 404
        finally:
            episodic.store = real_store


def test_mark_run_done_shrinks_frames_ttl(monkeypatch):
    """run 结束后：frames TTL 从 24h 缩到 1h（回看窗口），meta 保持 24h。"""
    import store as store_mod

    class FakePipe:
        def __init__(self):
            self.ops = []
        def hset(self, *a, **kw):
            self.ops.append(("hset", a, kw)); return self
        def expire(self, key, ttl):
            self.ops.append(("expire", key, ttl)); return self
        def execute(self):
            return []
        def delete(self, *a, **kw):
            self.ops.append(("delete", a, kw)); return self
        def rpush(self, key, body):
            self.ops.append(("rpush", key, body)); return self
        def ltrim(self, key, lo, hi):
            self.ops.append(("ltrim", key, lo, hi)); return self

    class FakeRedis:
        def __init__(self):
            self.pipes = []
            self.expires = {}   # mark_run_done 走直连 expire
        def pipeline(self):
            p = FakePipe()
            self.pipes.append(p)
            return p
        def hset(self, key, mapping=None, **kw):
            return 1
        def expire(self, key, ttl):
            self.expires[key] = ttl
            return 1
        def scan_iter(self, match=None):
            return iter(())
        def get(self, key):
            return None

    s = store_mod.Store(url="redis://127.0.0.1:1", db_path=":memory:")
    fake = FakeRedis()
    s._r = fake
    # 进行中：append_frame 保持 24h TTL + 2000 截断
    s.append_frame("run-x", "data: {}")
    ap = fake.pipes[-1]
    assert ("expire", "llmwork:run:run-x:frames", store_mod.TTL_RUN) in ap.ops
    assert ("ltrim", "llmwork:run:run-x:frames", -2000, -1) in ap.ops
    # 结束：frames 缩到 1h，meta 仍 24h
    s.mark_run_done("run-x", "")
    assert fake.expires == {
        "llmwork:run:run-x:meta": store_mod.TTL_RUN,        # meta 保持 24h
        "llmwork:run:run-x:frames": store_mod.TTL_RUN_DONE,  # frames 缩到 1h
    }
