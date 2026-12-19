"""统一存储层：Redis 优先，Redis 不可用时自动降级为进程内内存。

业内标准做法（12-factor / 云原生存储选型）：
- 会话（短期记忆）、run 事件缓冲、任务注册表、用户设置都走这里，接口统一；
- REDIS_URL 可配置（默认 redis://127.0.0.1:6379/0），启动时 PING 探活；
- Redis 挂了/没装 → 全量降级内存，功能不缺失（代价：跨重启持久化不可用）；
- 跨进程 MQ 通知用 Redis Pub/Sub（channel: llmwork:notify:{uid}），
  无 Redis 时由调用方降级为进程内 PushBus（scheduler.push_bus）。

Key 设计（均带 TTL，避免无限膨胀）：
  llmwork:thread:{uid}:{tid}      JSON  会话消息            TTL 7 天
  llmwork:run:{run_id}:meta       Hash   owner/done/created  TTL 24 小时
  llmwork:run:{run_id}:frames     List   SSE data 帧（不带 id 行，seq=索引+1）
  llmwork:task:{run_id}           JSON   任务记录             TTL 7 天
  llmwork:tasks:all               Set    全部任务 id（启动恢复扫描用）
  llmwork:setting:{uid}           Hash   用户设置
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque

REDIS_URL = "redis://127.0.0.1:6379/0"

TTL_THREAD = 7 * 86400
TTL_RUN = 24 * 3600
TTL_TASK = 7 * 86400


class Store:
    """Redis 优先的统一存储；连接失败自动降级内存（backend='memory'）。"""

    def __init__(self, url: str | None = None):
        self._r = None
        self._err = ""
        self._lock = threading.RLock()
        # 内存降级用
        self._m_threads: dict[str, dict] = {}
        self._m_runs: dict[str, dict] = {}
        self._m_tasks: dict[str, dict] = {}
        self._m_settings: dict[str, dict] = {}
        # MQ 观测：最近通知环形缓冲 + 计数器（管理页 Topic 状态用；进程内，重启清零）
        self.notify_log: deque = deque(maxlen=100)
        self.notify_stats = {"published": 0, "viaRedis": 0, "viaBus": 0}
        try:
            import redis as redis_mod

            self._r = redis_mod.Redis.from_url(
                url or REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=2.0,
            )
            self._r.ping()
        except Exception as e:  # Redis 不可用 → 内存降级
            self._r = None
            self._err = str(e)[:200]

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

    def save_thread(self, uid: str, tid: str, messages: list, created_at: float) -> None:
        key = f"llmwork:thread:{uid}:{tid}"
        data = json.dumps({"messages": messages, "created_at": created_at}, ensure_ascii=False)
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

    # ---- MQ 通知（Redis Pub/Sub；无 Redis 返回 False 由调用方降级）----

    NOTIFY_CHANNEL = "llmwork:notify:{uid}"

    def _record_notify(self, uid: str, payload: dict, via: str) -> None:
        """生产侧观测：记录一条最近通知（管理页 Topic 消息日志数据源）。"""
        self.notify_stats["published"] += 1
        self.notify_stats["viaRedis" if via == "redis" else "viaBus"] += 1
        self.notify_log.append({
            "ts": time.time(),
            "uid": uid,
            "channel": self.NOTIFY_CHANNEL.format(uid=uid),
            "type": str(payload.get("type", "")),
            "payload": payload,
            "via": via,  # redis=走了 Redis Pub/Sub；bus=进程内 PushBus 降级
        })

    def publish_notify(self, uid: str, payload: dict) -> bool:
        """发布用户通知事件。True=已走 Redis MQ；False=无 Redis，需调用方进程内降级。"""
        if not self._r:
            return False
        try:
            self._r.publish(
                self.NOTIFY_CHANNEL.format(uid=uid),
                json.dumps(payload, ensure_ascii=False),
            )
            self._record_notify(uid, payload, "redis")
            return True
        except Exception:
            return False

    def notify(self, uid: str, payload: dict) -> None:
        """统一入口：Redis MQ 优先，降级进程内 PushBus。"""
        if not self.publish_notify(uid, payload):
            try:
                from scheduler import push_bus

                push_bus.publish(uid, payload)
                self._record_notify(uid, payload, "bus")
            except Exception:
                pass

    def subscribe_bridge(self) -> object | None:
        """MQ 桥接：订阅 llmwork:notify:* 的 Pub/Sub 对象。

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
