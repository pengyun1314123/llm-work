"""统一存储层：Redis（热缓存）+ SQLite（episode 事实源）+ 内存（降级）三层。

业内标准做法（12-factor / 云原生存储选型）：
- 会话（短期记忆）、run 事件缓冲、任务注册表、用户设置都走这里，接口统一；
- REDIS_URL 可配置（默认 redis://127.0.0.1:6379/0），启动时 PING 探活；
- Redis 挂了/没装 → 全量降级内存，功能不缺失（代价：跨重启持久化不可用）；
- **episode（L1/L2 分层记忆）特例**：SQLite（.data/episodic.db）为事实源（source of
  truth，无 TTL 永久保留），Redis 仅作热缓存镜像——热读走 Redis（低延迟），列表/持久
  走 SQLite；Redis TTL 到期或重启丢数据不影响 episode 存活；附 FTS5 trigram 中文检索。
- 跨进程 MQ 通知（stream/pubsub/bus 三级）：
  1. Redis Streams 消费组（**要求 Redis >= 5.0**，2018-10 发布）：XADD 持久化
     （maxlen 2000 / TTL 24h）→ 桥接线程 XREADGROUP 消费 → 投递 PushBus 后 XACK；
     进程崩溃遗留 pending 由下次启动 XPENDING+XCLAIM 领回重投（at-least-once）；
  2. 服务端版本 < 5.0 → 自动降级 Redis Pub/Sub（llmwork:notify:{uid}，即发即失）；
  3. 无 Redis → 进程内 PushBus（scheduler.push_bus）。
  上层统一走 notify()，三个实现共享同一出口（桥接 → PushBus → /api/events），
  前端与业务代码均不感知底层实现，可无痛切换。

Key 设计（均带 TTL，避免无限膨胀）：
  llmwork:thread:{uid}:{tid}      JSON   会话消息（L0 原始对话热窗口）TTL 7 天
                                         （原文另有 .data/raw/raw-*.jsonl 永久归档）
  llmwork:episode:{uid}:{eid}     JSON   分层记忆 episode（L1/L2）Redis 热镜像 TTL 180 天；
                                         事实源在 SQLite（episodic.db），无 TTL
  llmwork:run:{run_id}:meta       Hash   owner/done/created  TTL 24 小时
  llmwork:run:{run_id}:frames     List   SSE data 帧（不带 id 行，seq=索引+1）
                                         TTL：进行中 24 小时；run 结束（done）后缩短为 6 小时回看窗口
  llmwork:task:{run_id}           JSON   任务记录             TTL 7 天
  llmwork:tasks:all               Set    全部任务 id（启动恢复扫描用）
  llmwork:setting:{uid}           Hash   用户设置            TTL 30 天
  llmwork:stream:notify           Stream MQ 通知（uid/payload） TTL 24 小时，maxlen 2000
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path

REDIS_URL = "redis://127.0.0.1:6379/0"

TTL_THREAD = 7 * 86400
TTL_EPISODE = 180 * 86400   # 分层记忆 episode 独立保留，远长于会话的 7 天
TTL_RUN = 24 * 3600
TTL_RUN_DONE = 6 * 3600     # run 结束后 frames 回看窗口缩到 6 小时（进行中保持 24h）
TTL_TASK = 7 * 86400
TTL_STREAM = 24 * 3600

# MQ：Redis Streams（最低版本要求 5.0；XADD/XREADGROUP/消费组/XPENDING/XACK/XINFO 均为 5.0 引入，
# 我们刻意不用 6.2 才有的 XAUTOCLAIM，以兼容到 5.0）
STREAM_KEY = "llmwork:stream:notify"
STREAM_GROUP = "bridge"
STREAM_MAXLEN = 2000
MIN_STREAM_VERSION = (5, 0, 0)


def parse_redis_version(v: str) -> tuple[int, ...]:
    """'8.10.3' → (8, 10, 3)；兼容 '7.2-rc1' 等后缀。解析失败返回 (0,)。"""
    m = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", str(v or ""))
    if not m:
        return (0,)
    parts = [int(m.group(1)), int(m.group(2))]
    if m.group(3) is not None:
        parts.append(int(m.group(3)))
    return tuple(parts)


class Store:
    """Redis 优先的统一存储；连接失败自动降级内存（backend='memory')。

    MQ 三级模式（self.mq_mode，启动时探测）：
    - "stream"：Redis >= 5.0，XADD 持久化 + 消费组（推荐，at-least-once）
    - "pubsub"：Redis < 5.0，PUBLISH 即发即失（兼容老服务端）
    - "bus"   ：无 Redis，进程内 PushBus
    """

    def __init__(self, url: str | None = None, db_path: str | None = None):
        self._r = None
        self._err = ""
        self._url = url or REDIS_URL
        self._lock = threading.RLock()
        self._bridge_r = None          # 桥接专用客户端（阻塞读需要更长 socket 超时）
        self.redis_version = ""
        self.mq_mode = "bus"           # stream | pubsub | bus
        self.db_path = db_path or str(Path(__file__).parent / ".data" / "episodic.db")
        self.db_error = ""
        # 内存降级用
        self._m_threads: dict[str, dict] = {}
        self._m_episodes: dict[str, dict] = {}
        self._m_runs: dict[str, dict] = {}
        self._m_tasks: dict[str, dict] = {}
        self._m_settings: dict[str, dict] = {}
        # MQ 观测：最近通知环形缓冲 + 计数器（管理页 Topic 状态用；进程内，重启清零）
        self.notify_log: deque = deque(maxlen=100)
        self.notify_stats = {"published": 0, "viaStream": 0, "viaPubsub": 0, "viaBus": 0}
        self._init_sqlite()
        try:
            import redis as redis_mod

            self._r = redis_mod.Redis.from_url(
                self._url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=2.0,
            )
            self._r.ping()
        except Exception as e:  # Redis 不可用 → 内存降级
            self._r = None
            self._err = str(e)[:200]
        self._detect_mq_mode()

    def _detect_mq_mode(self, version: str | None = None) -> None:
        """探测服务端版本决定 MQ 模式：>=5.0 走 Streams，<5.0 降级 Pub/Sub。

        version 参数用于测试注入模拟版本；生产不传，自动读 INFO server。
        """
        if not self._r:
            self.mq_mode = "bus"
            return
        if version is not None:
            self.redis_version = version
        else:
            try:
                self.redis_version = str(self._r.info("server").get("redis_version", ""))
            except Exception:
                self.redis_version = ""
        if parse_redis_version(self.redis_version) >= MIN_STREAM_VERSION:
            self.mq_mode = "stream"
        else:
            self.mq_mode = "pubsub"

    # ---- 状态 ----

    @property
    def backend(self) -> str:
        return "redis" if self._r else "memory"

    @property
    def error(self) -> str:
        return self._err

    def ping(self) -> bool:
        try:
            return bool(self._r and self._r.ping())
        except Exception:
            return False

    # ---- 会话（短期记忆）持久化 ----

    def save_thread(self, uid: str, tid: str, messages: list, created_at: float,
                    title: str = "", summary: str = "") -> None:
        key = f"llmwork:thread:{uid}:{tid}"
        data = json.dumps({"messages": messages, "created_at": created_at,
                           "title": title, "summary": summary}, ensure_ascii=False)
        if self._r:
            try:
                self._r.set(key, data, ex=TTL_THREAD)
                return
            except Exception:
                pass
        with self._lock:
            self._m_threads[key] = json.loads(data)

    def get_thread(self, uid: str, tid: str) -> dict | None:
        key = f"llmwork:thread:{uid}:{tid}"
        if self._r:
            try:
                raw = self._r.get(key)
                if raw:
                    return json.loads(raw)
                return None
            except Exception:
                pass
        with self._lock:
            return self._m_threads.get(key)

    def list_threads(self, uid: str) -> list[dict]:
        prefix = f"llmwork:thread:{uid}:"
        out: list[dict] = []
        if self._r:
            try:
                for key in self._r.scan_iter(match=prefix + "*"):
                    raw = self._r.get(key)
                    if raw:
                        d = json.loads(raw)
                        out.append({
                            "id": key.removeprefix(prefix),
                            "messages": d.get("messages", []),
                            "created_at": d.get("created_at", 0),
                            "title": d.get("title", ""),
                            "summary": d.get("summary", ""),
                        })
                return sorted(out, key=lambda x: -x["created_at"])
            except Exception:
                pass
        with self._lock:
            for key, d in self._m_threads.items():
                if key.startswith(prefix):
                    out.append({
                        "id": key.removeprefix(prefix),
                        "messages": d.get("messages", []),
                        "created_at": d.get("created_at", 0),
                        "title": d.get("title", ""),
                        "summary": d.get("summary", ""),
                    })
        return sorted(out, key=lambda x: -x["created_at"])

    def delete_thread(self, uid: str, tid: str) -> None:
        key = f"llmwork:thread:{uid}:{tid}"
        if self._r:
            try:
                self._r.delete(key)
                return
            except Exception:
                pass
        with self._lock:
            self._m_threads.pop(key, None)

    # ---- SQLite：episode 事实源（无 TTL 永久保留）+ FTS5 中文检索 ----

    def _init_sqlite(self) -> None:
        """episode 事实源库：三列表 + FTS5 trigram（中文子串匹配，SQLite >= 3.34）。"""
        self._db: sqlite3.Connection | None = None
        self._db_lock = threading.RLock()
        try:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.db_path, check_same_thread=False)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS episodes(
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    data TEXT NOT NULL,
                    thread_id TEXT DEFAULT '',
                    level TEXT DEFAULT 'L1',
                    created_at REAL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_ep_user
                    ON episodes(user_id, created_at DESC);
                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                    eid UNINDEXED, user_id UNINDEXED, summary, tokenize='trigram'
                );
            """)
            db.commit()
            self._db = db
        except Exception as e:
            self._db = None
            self.db_error = str(e)[:200]
        else:
            # 旧版迁移：此前 episode 只存 Redis（TTL 180 天），启动时一次性回填 SQLite
            self._migrate_redis_episodes()

    def _migrate_redis_episodes(self) -> int:
        """把 Redis 里仅存的 episode 回填 SQLite（INSERT OR IGNORE 幂等；仅初始化时调用）。"""
        if not self._db or not self._r:
            return 0
        n = 0
        try:
            for key in self._r.scan_iter(match="llmwork:episode:*"):
                raw = self._r.get(key)
                if not raw:
                    continue
                try:
                    d = json.loads(raw)
                except Exception:
                    continue
                eid = key.rsplit(":", 1)[-1]
                uid = d.get("userId", "")
                if not uid:
                    continue
                with self._db_lock:
                    cur = self._db.execute(
                        "INSERT OR IGNORE INTO episodes(id,user_id,data,thread_id,level,created_at)"
                        " VALUES(?,?,?,?,?,?)",
                        (eid, uid, json.dumps(d, ensure_ascii=False),
                         d.get("threadId", ""), d.get("level", "L1"),
                         d.get("createdAt", 0.0)),
                    )
                    if cur.rowcount:
                        n += 1
                        self._db.execute(
                            "INSERT OR IGNORE INTO episodes_fts(eid,user_id,summary) VALUES(?,?,?)",
                            (eid, uid, d.get("summary", "")),
                        )
            if n:
                self._db.commit()
        except Exception:
            return n
        return n

    def _ep_row(self, data: dict) -> tuple:
        return (
            data.get("id", ""), data.get("userId", ""),
            json.dumps(data, ensure_ascii=False),
            data.get("threadId", ""), data.get("level", "L1"),
            data.get("createdAt", 0.0),
        )

    def _ep_write_sqlite(self, data: dict) -> None:
        if not self._db:
            return
        with self._db_lock:
            self._db.execute(
                "INSERT OR REPLACE INTO episodes(id,user_id,data,thread_id,level,created_at)"
                " VALUES(?,?,?,?,?,?)", self._ep_row(data),
            )
            self._db.execute("DELETE FROM episodes_fts WHERE eid=?", (data.get("id", ""),))
            self._db.execute(
                "INSERT INTO episodes_fts(eid,user_id,summary) VALUES(?,?,?)",
                (data.get("id", ""), data.get("userId", ""), data.get("summary", "")),
            )
            self._db.commit()

    def _ep_delete_sqlite(self, eid: str) -> bool:
        if not self._db:
            return False
        with self._db_lock:
            cur = self._db.execute("DELETE FROM episodes WHERE id=?", (eid,))
            self._db.execute("DELETE FROM episodes_fts WHERE eid=?", (eid,))
            self._db.commit()
            return bool(cur.rowcount)

    def search_episodes_fts(self, uid: str, query: str, limit: int = 12) -> list[dict]:
        """FTS5 trigram 中文子串匹配：返回命中的 episode 列表（供关键词通道补候选）。"""
        q = (query or "").strip()
        if not self._db or len(q) < 3:  # trigram 最少 3 字符
            return []
        try:
            with self._db_lock:
                rows = self._db.execute(
                    "SELECT e.data FROM episodes_fts f"
                    " JOIN episodes e ON e.id = f.eid"
                    " WHERE episodes_fts MATCH ? AND f.user_id = ? LIMIT ?",
                    (q, uid, limit),
                ).fetchall()
            return [json.loads(r[0]) for r in rows]
        except Exception:
            return []

    @property
    def sqlite_ready(self) -> bool:
        return self._db is not None

    # ---- 分层记忆 episode（L1 会话摘要 / L2 主题聚合）----
    # SQLite 事实源（无 TTL）+ Redis 热缓存镜像（TTL 180 天）+ 内存兜底

    def save_episode(self, uid: str, eid: str, data: dict) -> None:
        key = f"llmwork:episode:{uid}:{eid}"
        self._ep_write_sqlite(data)  # 事实源，写失败会在 db_error 留痕
        if self._r:
            try:
                self._r.set(key, json.dumps(data, ensure_ascii=False), ex=TTL_EPISODE)
                return
            except Exception:
                pass
        with self._lock:
            self._m_episodes[key] = json.loads(json.dumps(data, ensure_ascii=False))

    def get_episode(self, uid: str, eid: str) -> dict | None:
        key = f"llmwork:episode:{uid}:{eid}"
        if self._r:
            try:
                raw = self._r.get(key)
                if raw:
                    return json.loads(raw)
            except Exception:
                pass
        if self._db:
            try:
                with self._db_lock:
                    row = self._db.execute(
                        "SELECT data FROM episodes WHERE id=?", (eid,)).fetchone()
                if row:
                    return json.loads(row[0])
            except Exception:
                pass
        with self._lock:
            return self._m_episodes.get(key)

    def list_episodes(self, uid: str) -> list[dict]:
        """列表走 SQLite 事实源（Redis 镜像可能 TTL 到期/不完整，不做列表来源）。"""
        if self._db:
            try:
                with self._db_lock:
                    rows = self._db.execute(
                        "SELECT data FROM episodes WHERE user_id=?"
                        " ORDER BY created_at DESC", (uid,)).fetchall()
                return [json.loads(r[0]) for r in rows]
            except Exception:
                pass
        prefix = f"llmwork:episode:{uid}:"
        out: list[dict] = []
        if self._r:
            try:
                for key in self._r.scan_iter(match=prefix + "*"):
                    raw = self._r.get(key)
                    if raw:
                        out.append(json.loads(raw))
                return sorted(out, key=lambda x: -x.get("createdAt", 0))
            except Exception:
                pass
        with self._lock:
            for key, d in self._m_episodes.items():
                if key.startswith(prefix):
                    out.append(d)
        return sorted(out, key=lambda x: -x.get("createdAt", 0))

    def delete_episode(self, uid: str, eid: str) -> bool:
        key = f"llmwork:episode:{uid}:{eid}"
        ok_sql = self._ep_delete_sqlite(eid)
        ok_cache = False
        if self._r:
            try:
                ok_cache = bool(self._r.delete(key))
            except Exception:
                pass
        with self._lock:
            ok_cache = ok_cache or (self._m_episodes.pop(key, None) is not None)
        return ok_sql or ok_cache

    # ---- run 事件缓冲（断点续传，跨重启可回放）----

    def register_run(self, run_id: str, owner: str) -> None:
        if not self._r:
            return
        try:
            p = self._r.pipeline()
            p.hset(f"llmwork:run:{run_id}:meta", mapping={
                "owner": owner, "done": "0", "created": str(time.time()),
            })
            p.delete(f"llmwork:run:{run_id}:frames")
            p.expire(f"llmwork:run:{run_id}:meta", TTL_RUN)
            p.execute()
        except Exception:
            pass

    def append_frame(self, run_id: str, frame_body: str) -> None:
        """追加 SSE data 帧（不含 id 行；回放时 seq = 列表索引+1）。"""
        if not self._r:
            return
        try:
            key = f"llmwork:run:{run_id}:frames"
            p = self._r.pipeline()
            p.rpush(key, frame_body)
            p.ltrim(key, -2000, -1)  # 与内存 RunBuffer 的 maxlen=2000 一致
            p.expire(key, TTL_RUN)
            p.execute()
        except Exception:
            pass

    def mark_run_done(self, run_id: str, error: str = "") -> None:
        if not self._r:
            return
        try:
            mapping = {"done": "1"}
            if error:
                mapping["error"] = error[:300]
            self._r.hset(f"llmwork:run:{run_id}:meta", mapping=mapping)
            self._r.expire(f"llmwork:run:{run_id}:meta", TTL_RUN)
            # run 已结束且客户端收完帧：回放价值只剩「回看刚结束的回答」，frames 缩到 6h。
            # frames 过期后 load_run 会重建 done=1 的空缓冲，续传请求立即结束、无副作用；
            # 会话最终文本在 thread key（TTL 7 天）里独立存在，不受影响。
            self._r.expire(f"llmwork:run:{run_id}:frames", TTL_RUN_DONE)
        except Exception:
            pass

    def load_run(self, run_id: str) -> dict | None:
        """跨重启恢复：读 Redis 重建缓冲。返回 {owner, done, frames, error} 或 None。"""
        if not self._r:
            return None
        try:
            meta = self._r.hgetall(f"llmwork:run:{run_id}:meta")
            if not meta:
                return None
            frames = self._r.lrange(f"llmwork:run:{run_id}:frames", 0, -1)
            return {
                "owner": meta.get("owner", "anonymous"),
                "done": meta.get("done") == "1",
                "error": meta.get("error", ""),
                "frames": frames,
            }
        except Exception:
            return None

    # ---- 任务注册表（可恢复任务）----

    def save_task(self, rec: dict) -> None:
        run_id = rec.get("runId", "")
        key = f"llmwork:task:{run_id}"
        data = json.dumps(rec, ensure_ascii=False)
        if self._r:
            try:
                p = self._r.pipeline()
                p.set(key, data, ex=TTL_TASK)
                p.sadd("llmwork:tasks:all", run_id)
                p.execute()
                return
            except Exception:
                pass
        with self._lock:
            self._m_tasks[run_id] = json.loads(data)

    def get_task(self, run_id: str) -> dict | None:
        if self._r:
            try:
                raw = self._r.get(f"llmwork:task:{run_id}")
                if raw:
                    return json.loads(raw)
                return None
            except Exception:
                pass
        with self._lock:
            return self._m_tasks.get(run_id)

    def all_tasks(self) -> list[dict]:
        """全部任务记录（启动恢复扫描用）。"""
        out: list[dict] = []
        if self._r:
            try:
                ids = list(self._r.smembers("llmwork:tasks:all"))
                p = self._r.pipeline()
                for i in ids:
                    p.get(f"llmwork:task:{i}")
                for raw in p.execute():
                    if raw:
                        out.append(json.loads(raw))
                return out
            except Exception:
                pass
        with self._lock:
            out = list(self._m_tasks.values())
        return out

    def update_task(self, run_id: str, **fields) -> None:
        rec = self.get_task(run_id)
        if not rec:
            return
        rec.update(fields)
        rec["updatedAt"] = time.time()
        self.save_task(rec)

    # ---- 用户设置（页面选项的持久化，随 Redis 跨重启）----

    def set_setting(self, uid: str, key: str, value) -> None:
        hkey = f"llmwork:setting:{uid}"
        val = json.dumps(value)
        if self._r:
            try:
                self._r.hset(hkey, key, val)
                self._r.expire(hkey, 30 * 86400)
                return
            except Exception:
                pass
        with self._lock:
            self._m_settings.setdefault(uid, {})[key] = json.loads(val)

    def get_setting(self, uid: str, key: str, default=None):
        hkey = f"llmwork:setting:{uid}"
        if self._r:
            try:
                raw = self._r.hget(hkey, key)
                return json.loads(raw) if raw is not None else default
            except Exception:
                pass
        with self._lock:
            raw = self._m_settings.get(uid, {}).get(key)
            return raw if raw is not None else default

    # ---- MQ 通知（stream/pubsub/bus 三级；上层统一走 notify()）----

    NOTIFY_CHANNEL = "llmwork:notify:{uid}"

    def _record_notify(self, uid: str, payload: dict, via: str) -> None:
        """生产侧观测：记录一条最近通知（管理页 Topic 消息日志数据源）。"""
        self.notify_stats["published"] += 1
        key = {"stream": "viaStream", "pubsub": "viaPubsub", "bus": "viaBus"}.get(via)
        if key:
            self.notify_stats[key] += 1
        self.notify_log.append({
            "ts": time.time(),
            "uid": uid,
            "channel": self.NOTIFY_CHANNEL.format(uid=uid),
            "type": str(payload.get("type", "")),
            "payload": payload,
            "via": via,  # stream=Redis Streams；pubsub=Redis Pub/Sub 降级；bus=进程内 PushBus
        })

    def publish_notify(self, uid: str, payload: dict) -> bool:
        """发布用户通知事件。True=已走 Redis MQ；False=无 Redis，需调用方进程内降级。

        stream 模式：XADD 到 llmwork:stream:notify（maxlen 2000 防膨胀、TTL 24h），
        消息持久化，消费组未消费的会在桥接重启后被领回重投（at-least-once）。
        pubsub 模式（服务端 <5.0）：PUBLISH 即发即失。
        """
        if not self._r:
            return False
        body = json.dumps(payload, ensure_ascii=False)
        try:
            if self.mq_mode == "stream":
                p = self._r.pipeline()
                p.xadd(STREAM_KEY,
                       {"uid": uid, "payload": body, "type": str(payload.get("type", ""))},
                       maxlen=STREAM_MAXLEN, approximate=True)
                p.expire(STREAM_KEY, TTL_STREAM)
                p.execute()
                via = "stream"
            else:
                self._r.publish(self.NOTIFY_CHANNEL.format(uid=uid), body)
                via = "pubsub"
            self._record_notify(uid, payload, via)
            return True
        except Exception:
            return False

    def notify(self, uid: str, payload: dict) -> None:
        """统一入口：Redis MQ（stream 优先，版本不足退 pubsub）→ 进程内 PushBus。"""
        if not self.publish_notify(uid, payload):
            try:
                from scheduler import push_bus

                push_bus.publish(uid, payload)
                self._record_notify(uid, payload, "bus")
            except Exception:
                pass

    # ---- MQ 桥接：Streams 消费组 ----

    def _bridge_client(self):
        """桥接专用 Redis 客户端：XREADGROUP 阻塞读需要比通用客户端更长的 socket 超时。"""
        if self._bridge_r is None:
            import redis as redis_mod

            self._bridge_r = redis_mod.Redis.from_url(
                self._url,
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=15.0,  # 必须 > XREADGROUP block 时长
            )
        return self._bridge_r

    def stream_bridge_init(self, consumer: str) -> bool:
        """消费组初始化：建组（幂等）+ 领回上次进程遗留的 pending 消息重投。

        遗留 pending = 上个桥接进程投递到一半崩溃、未 XACK 的消息（at-least-once 保证）。
        用 XPENDING+XCLAIM（5.0 可用），刻意不用 6.2 才有的 XAUTOCLAIM。
        """
        if not self._r or self.mq_mode != "stream":
            return False
        try:
            try:
                self._r.xgroup_create(STREAM_KEY, STREAM_GROUP, id="0", mkstream=True)
            except Exception as e:
                if "BUSYGROUP" not in str(e):
                    raise
            try:
                pend = self._r.xpending_range(STREAM_KEY, STREAM_GROUP, min="-", max="+", count=200)
                ids = [p["message_id"] for p in pend]
                if ids:
                    self._r.xclaim(STREAM_KEY, STREAM_GROUP, consumer, min_idle_time=0,
                                   message_ids=ids)
            except Exception:
                pass
            # 治理：清理空闲 >30 分钟且无 pending 的旧消费者（进程名带 pid，重启会累积）
            try:
                for c in self._r.xinfo_consumers(STREAM_KEY, STREAM_GROUP):
                    if c.get("name") != consumer and c.get("pending", 0) == 0 \
                            and c.get("idle", 0) > 30 * 60 * 1000:
                        self._r.xgroup_delconsumer(STREAM_KEY, STREAM_GROUP, c["name"])
            except Exception:
                pass
            return True
        except Exception:
            return False

    def stream_bridge_consume(self, consumer: str, count: int = 10, block_ms: int = 5000) -> list:
        """阻塞读取消费组内从未投递的新消息。返回 [(entry_id, uid, payload)]，由调用方 XACK。"""
        c = self._bridge_client()
        resp = c.xreadgroup(STREAM_GROUP, consumer, {STREAM_KEY: ">"}, count=count, block=block_ms)
        out: list = []
        for _stream, entries in (resp or []):
            for eid, fields in entries:
                try:
                    payload = json.loads(fields.get("payload", "{}"))
                except Exception:
                    payload = {}
                out.append((eid, str(fields.get("uid", "")), payload))
        return out

    def stream_ack(self, ids: list) -> None:
        """消息已投递到 PushBus 后确认（从 pending 列表移除）。"""
        if not ids:
            return
        try:
            self._r.xack(STREAM_KEY, STREAM_GROUP, *ids)
        except Exception:
            pass

    def stream_info(self) -> dict | None:
        """Streams 状态（管理页 Topic 数据源）：长度/组 pending/消费者/最近历史。

        消费组不存在时幂等建组（BUSYGROUP 容忍），保证早于桥接启动的消息也能被消费。
        """
        if not self._r or self.mq_mode != "stream":
            return None
        try:
            try:
                self._r.xgroup_create(STREAM_KEY, STREAM_GROUP, id="0", mkstream=True)
            except Exception as e:
                if "BUSYGROUP" not in str(e):
                    raise
            info: dict = {"key": STREAM_KEY, "group": STREAM_GROUP, "maxlen": STREAM_MAXLEN}
            info["length"] = self._r.xlen(STREAM_KEY)
            try:
                for g in self._r.xinfo_groups(STREAM_KEY):
                    if g.get("name") == STREAM_GROUP:
                        info["pending"] = g.get("pending", 0)
                        info["consumers"] = g.get("consumers", 0)
                        info["lastDeliveredId"] = str(g.get("last-delivered-id", ""))
                info["consumerDetails"] = [
                    {"name": c.get("name"), "pending": c.get("pending", 0),
                     "idleMs": c.get("idle", 0)}
                    for c in self._r.xinfo_consumers(STREAM_KEY, STREAM_GROUP)
                ]
            except Exception:
                pass
            recent = []
            for eid, fields in self._r.xrevrange(STREAM_KEY, count=100):
                try:
                    payload = json.loads(fields.get("payload", "{}"))
                except Exception:
                    payload = {"raw": str(fields.get("payload", ""))[:200]}
                uid = str(fields.get("uid", ""))
                ts = int(str(eid).split("-")[0]) / 1000
                recent.append({
                    "ts": ts, "uid": uid,
                    "channel": self.NOTIFY_CHANNEL.format(uid=uid),
                    "type": str(fields.get("type", payload.get("type", ""))),
                    "payload": payload,
                    "via": "stream",
                })
            info["recent"] = recent
            return info
        except Exception as e:
            return {"error": str(e)[:120]}

    def subscribe_bridge(self) -> object | None:
        """MQ 桥接（pubsub 降级模式）：订阅 llmwork:notify:* 的 Pub/Sub 对象。

        返回 pubsub 对象（调用方负责在后台线程 run 并自行解析 uid/payload
        投递给 push_bus；无 Redis 返回 None）。
        """
        if not self._r:
            return None
        try:
            ps = self._r.pubsub(ignore_subscribe_messages=True)
            ps.psubscribe("llmwork:notify:*")
            return ps
        except Exception:
            return None


# 全局单例（import 时探活一次，~1.5s 超时；失败即降级内存）
store = Store()
