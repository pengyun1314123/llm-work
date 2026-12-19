"""Redis 管理与 Topic 状态（仅 admin 账号可用）。

两块能力：
1. 数据管理 /api/redisadmin/overview|keys|key（查看/编辑/删除/改 TTL）：
   - 只允许操作 llmwork:* 前缀的键（我们创建的数据），不碰其他业务数据；
   - Redis 在跑 → 直接读写 Redis；Redis 挂了（内存降级模式）→ 兜底读内存字典，
     页面照样可用（能看 thread/task/setting，run 缓冲内存模式本就不落盘）；
   - 编辑语义：string 整值替换；hash 可整表替换或单字段更新；list/set 整表替换；
     未显式传 TTL 时保留原 TTL（我们的键都设计带 TTL，避免编辑后变成永不过期）。
2. Topic 状态 /api/redisadmin/topics：只查我们使用的 topic（llmwork:notify:{uid}）：
   - 生产者/消费者为代码内静态登记（含出处），实时订阅数来自 PUBSUB CHANNELS/NUMSUB；
   - MQ 模式三级：Redis>=5.0 → Streams 消费组（持久化，历史 XRANGE 真实回放）；
     <5.0 → Pub/Sub（即发即失，展示生产侧环形日志）；无 Redis → 进程内 PushBus。

app.py 通过 include_router 挂载；鉴权：登录且 user.id == "admin"。
"""
from __future__ import annotations

import json
import time

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from auth import user_from_header, User
from store import store
import scheduler

router = APIRouter(prefix="/api/redisadmin", tags=["redisadmin"])

KEY_PREFIX = "llmwork:"
SCAN_LIMIT = 500          # 键列表单次最多返回数（防大库刷屏）
LIST_VALUE_CAP = 2000     # list/set 详情最多读多少条

# 我们创建的键族（store.py Key 设计的镜像，供分类统计）
FAMILIES = [
    ("llmwork:thread:",  "string", "会话消息（短期记忆持久化）", "7 天"),
    ("llmwork:run:",     "hash/list", "run 事件缓冲（meta + frames，断点续传）", "24 小时"),
    ("llmwork:task:",    "string", "可恢复任务记录", "7 天"),
    ("llmwork:tasks:all", "set", "全部任务 id 索引（启动恢复扫描）", "不过期"),
    ("llmwork:setting:", "hash", "用户页面设置持久化", "30 天"),
    ("llmwork:stream:",  "stream", "MQ 通知流（消费组 bridge，持久化历史）", "24 小时"),
]


def _admin_user(authorization: str | None = Header(default=None)) -> User:
    u = user_from_header(authorization)
    if not u:
        raise HTTPException(401, "Redis 管理需要登录后使用")
    if u.id != "admin":
        raise HTTPException(403, "Redis 管理页仅 admin 账号可用（可查看与编辑全量数据）")
    return u


def _family(key: str) -> str:
    if key.startswith("llmwork:thread:"):
        return "thread 会话"
    if key == "llmwork:tasks:all":
        return "tasks:all 索引"
    if key.startswith("llmwork:run:") and key.endswith(":meta"):
        return "run meta"
    if key.startswith("llmwork:run:") and key.endswith(":frames"):
        return "run frames"
    if key.startswith("llmwork:run:"):
        return "run 其他"
    if key.startswith("llmwork:task:"):
        return "task 任务"
    if key.startswith("llmwork:setting:"):
        return "setting 设置"
    if key.startswith("llmwork:stream:"):
        return "notify MQ 流"
    return "other"


def _check_key(key: str) -> None:
    if not key.startswith(KEY_PREFIX):
        raise HTTPException(400, f"只允许操作 {KEY_PREFIX}* 前缀的键（我们创建的数据）")
    if any(ch in key for ch in ("\n", "\r")):
        raise HTTPException(400, "非法键名")


# ---- 底层访问：Redis 优先，内存降级兜底 ----

def _memory_keys() -> list[str]:
    """内存降级模式下我们拥有的全部键（run 缓冲内存模式不落盘，故没有）。"""
    ks = set(store._m_threads.keys())
    ks |= {f"llmwork:task:{rid}" for rid in store._m_tasks}
    ks |= {f"llmwork:setting:{uid}" for uid in store._m_settings if store._m_settings[uid]}
    return sorted(ks)


def _scan_keys(pattern: str = "llmwork:*") -> list[str]:
    if store.backend == "redis":
        try:
            out = []
            for k in store._r.scan_iter(match=pattern):
                out.append(k)
                if len(out) >= SCAN_LIMIT:
                    break
            return sorted(out)
        except Exception as e:
            raise HTTPException(502, f"Redis 读取失败：{e}")
    ks = _memory_keys()
    import fnmatch
    return [k for k in ks if fnmatch.fnmatch(k, pattern)][:SCAN_LIMIT]


def _preview(text: str, width: int = 120) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= width else text[:width] + "…"


def _get_value(key: str) -> dict:
    """按类型读出完整值：返回 {type, ttl, sizeBytes, value, parsed?}。"""
    if store.backend == "redis":
        try:
            r = store._r
            ktype = r.type(key)
            if ktype == "none":
                raise HTTPException(404, f"键不存在：{key}")
            ttl = r.ttl(key)
            size = r.memory_usage(key) or 0
            out: dict = {"type": ktype, "ttl": ttl, "sizeBytes": size}
            if ktype == "string":
                raw = r.get(key) or ""
                out["value"] = raw
                try:
                    out["parsed"] = json.loads(raw)
                    out["isJson"] = True
                except Exception:
                    out["isJson"] = False
            elif ktype == "hash":
                out["value"] = r.hgetall(key)
            elif ktype == "list":
                out["value"] = r.lrange(key, 0, LIST_VALUE_CAP - 1)
                out["length"] = r.llen(key)
            elif ktype == "set":
                out["value"] = sorted(r.smembers(key))
                out["length"] = r.scard(key)
            elif ktype == "zset":
                out["value"] = [[m, s] for m, s in r.zrange(key, 0, -1, withscores=True)]
            else:
                out["value"] = f"（暂不支持在线编辑的类型：{ktype}）"
            return out
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(502, f"Redis 读取失败：{e}")
    # 内存降级
    if key in store._m_threads:
        raw = json.dumps(store._m_threads[key], ensure_ascii=False)
        return {"type": "string", "ttl": None, "sizeBytes": len(raw), "value": raw,
                "parsed": store._m_threads[key], "isJson": True,
                "note": "内存降级模式：无 TTL 跟踪"}
    if key.startswith("llmwork:task:"):
        rec = store._m_tasks.get(key.removeprefix("llmwork:task:"))
        if rec is None:
            raise HTTPException(404, f"键不存在：{key}")
        raw = json.dumps(rec, ensure_ascii=False)
        return {"type": "string", "ttl": None, "sizeBytes": len(raw), "value": raw,
                "parsed": rec, "isJson": True, "note": "内存降级模式：无 TTL 跟踪"}
    if key.startswith("llmwork:setting:"):
        fields = store._m_settings.get(key.removeprefix("llmwork:setting:"), {})
        return {"type": "hash", "ttl": None, "sizeBytes": len(json.dumps(fields)),
                "value": {k: json.dumps(v, ensure_ascii=False) for k, v in fields.items()},
                "note": "内存降级模式：无 TTL 跟踪"}
    raise HTTPException(404, f"键不存在：{key}")


def _put_value(key: str, value, ttl_seconds: float | None = None, hash_field: str | None = None) -> dict:
    """写入/更新。value：string→str；hash→dict 或配合 hash_field 单字段；list/set→list[str]。"""
    _check_key(key)
    if store.backend == "redis":
        try:
            r = store._r
            ktype = r.type(key)
            exists = ktype != "none"
            # 未显式给 TTL 时保留原 TTL（我们的键设计都带 TTL，编辑不应让它们永生）
            keep_ttl = r.ttl(key) if exists and ttl_seconds is None else None

            if ktype == "hash" and hash_field is None and exists and not isinstance(value, dict):
                raise HTTPException(400, "hash 键请提交 {字段: 值} 对象，或指定 hashField 更新单字段")
            if ktype in ("list", "set") and not isinstance(value, list):
                raise HTTPException(400, f"{ktype} 键请提交字符串数组")

            p = r.pipeline()
            if ktype == "hash" and hash_field is not None:
                p.hset(key, hash_field, str(value))
            elif ktype == "hash":
                p.delete(key)
                mapping = {str(k): str(v) for k, v in dict(value).items()}
                if mapping:
                    p.hset(key, mapping=mapping)
            elif ktype == "list":
                p.delete(key)
                if value:
                    p.rpush(key, *[str(v) for v in value])
            elif ktype == "set":
                p.delete(key)
                if value:
                    p.sadd(key, *[str(v) for v in value])
            else:  # string（含新建键默认为 string）
                if isinstance(value, (dict, list)):
                    raise HTTPException(400, "string 键请提交字符串（对象请先序列化为 JSON 文本）")
                p.set(key, str(value))
            if ttl_seconds is not None:
                if ttl_seconds == -1:
                    p.persist(key)
                elif ttl_seconds > 0:
                    p.expire(key, int(ttl_seconds))
            elif keep_ttl is not None and keep_ttl > 0:
                p.expire(key, keep_ttl)
            p.execute()
            return {"key": key, "type": ktype if exists else "string", "updated": True,
                    "ttlApplied": ttl_seconds if ttl_seconds is not None else keep_ttl}
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(502, f"Redis 写入失败：{e}")
    # 内存降级：thread/task 存 string（JSON 可解析则存对象），setting 存 hash
    def _maybe_parse(v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return v
        return v

    if key.startswith("llmwork:setting:"):
        uid = key.removeprefix("llmwork:setting:")
        d = store._m_settings.setdefault(uid, {})
        if hash_field is not None:
            d[hash_field] = _maybe_parse(str(value))
        elif isinstance(value, dict):
            store._m_settings[uid] = {str(k): _maybe_parse(str(v)) for k, v in value.items()}
        else:
            raise HTTPException(400, "setting 键是 hash，请提交 {字段: 值} 对象或指定 hashField")
        return {"key": key, "type": "hash", "updated": True, "ttlApplied": None}
    if key in store._m_threads or key.startswith("llmwork:thread:"):
        store._m_threads[key] = _maybe_parse(str(value))
        return {"key": key, "type": "string", "updated": True, "ttlApplied": None}
    if key.startswith("llmwork:task:"):
        store._m_tasks[key.removeprefix("llmwork:task:")] = _maybe_parse(str(value))
        return {"key": key, "type": "string", "updated": True, "ttlApplied": None}
    raise HTTPException(400, f"内存降级模式暂不支持新建该键：{key}（仅支持 thread/task/setting）")


def _delete_key(key: str) -> None:
    _check_key(key)
    if store.backend == "redis":
        try:
            n = store._r.delete(key)
            if not n:
                raise HTTPException(404, f"键不存在：{key}")
            return
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(502, f"Redis 删除失败：{e}")
    if key in store._m_threads:
        store._m_threads.pop(key, None)
    elif key.startswith("llmwork:task:"):
        store._m_tasks.pop(key.removeprefix("llmwork:task:"), None)
    elif key.startswith("llmwork:setting:"):
        store._m_settings.pop(key.removeprefix("llmwork:setting:"), None)
    else:
        raise HTTPException(404, f"键不存在：{key}")


# ---- API：数据管理 ----

@router.get("/overview")
async def overview(user: User = Depends(_admin_user)):
    """存储概览：后端状态、Redis INFO、键族统计（只统计我们创建的 llmwork:*）。"""
    keys = _scan_keys("llmwork:*")
    fam_stats: dict[str, dict] = {}
    if store.backend == "redis":
        try:
            p = store._r.pipeline()
            for k in keys:
                p.memory_usage(k)
            sizes = p.execute()
        except Exception:
            sizes = [0] * len(keys)
        for k, s in zip(keys, sizes):
            fam = _family(k)
            st = fam_stats.setdefault(fam, {"family": fam, "count": 0, "sizeBytes": 0})
            st["count"] += 1
            st["sizeBytes"] += s or 0
        info = {}
        try:
            server = store._r.info("server")
            mem = store._r.info("memory")
            info = {
                "version": server.get("redis_version"),
                "uptimeDays": round((server.get("uptime_in_seconds", 0)) / 86400, 1),
                "usedMemoryHuman": mem.get("used_memory_human"),
                "usedMemoryBytes": mem.get("used_memory"),
                "connectedClients": store._r.info("clients").get("connected_clients"),
                "db0Keys": store._r.info("keyspace").get("db0", {}).get("keys", 0)
                           if isinstance(store._r.info("keyspace").get("db0"), dict)
                           else store._r.info("keyspace").get("db0"),
            }
        except Exception as e:
            info = {"error": str(e)[:120]}
        return {
            "backend": "redis",
            "redis": info,
            "totalKeys": len(keys),
            "totalSizeBytes": sum(f["sizeBytes"] for f in fam_stats.values()),
            "families": sorted(fam_stats.values(), key=lambda x: -x["count"]),
            "scanLimit": SCAN_LIMIT,
        }
    # 内存降级
    for k in keys:
        fam = _family(k)
        st = fam_stats.setdefault(fam, {"family": fam, "count": 0, "sizeBytes": 0})
        st["count"] += 1
    return {
        "backend": "memory",
        "redis": {"error": store.error or "Redis 不可用（已降级内存）"},
        "totalKeys": len(keys),
        "totalSizeBytes": 0,
        "families": sorted(fam_stats.values(), key=lambda x: -x["count"]),
        "scanLimit": SCAN_LIMIT,
        "note": "内存降级模式：仅 thread/task/setting 有内存兜底数据，run 缓冲不落盘",
    }


@router.get("/keys")
async def list_keys(pattern: str = "llmwork:*", user: User = Depends(_admin_user)):
    """键列表（SCAN，最多 500 条）：key / type / ttl / 大小 / 预览。"""
    if not pattern.startswith(KEY_PREFIX):
        raise HTTPException(400, f"只允许查询 {KEY_PREFIX}* 模式")
    keys = _scan_keys(pattern)
    out = []
    if store.backend == "redis":
        try:
            p = store._r.pipeline()
            for k in keys:
                p.type(k)
                p.ttl(k)
                p.memory_usage(k)
            rows = p.execute()
        except Exception as e:
            raise HTTPException(502, f"Redis 读取失败：{e}")
        for i, k in enumerate(keys):
            ktype, ttl, size = rows[i * 3], rows[i * 3 + 1], rows[i * 3 + 2]
            preview = ""
            try:
                if ktype == "string":
                    preview = _preview(store._r.get(k) or "")
                elif ktype == "hash":
                    preview = _preview(json.dumps(store._r.hgetall(k), ensure_ascii=False))
                elif ktype == "list":
                    preview = _preview(json.dumps(store._r.lrange(k, 0, 2), ensure_ascii=False))
                elif ktype == "set":
                    preview = _preview(json.dumps(sorted(store._r.smembers(k))[:3], ensure_ascii=False))
            except Exception:
                pass
            out.append({"key": k, "type": ktype, "ttl": ttl, "sizeBytes": size or 0,
                        "family": _family(k), "preview": preview})
        return {"pattern": pattern, "count": len(out), "truncated": len(out) >= SCAN_LIMIT, "keys": out}
    # 内存降级
    for k in keys:
        try:
            v = _get_value(k)
            preview = _preview(v["value"] if isinstance(v["value"], str)
                               else json.dumps(v["value"], ensure_ascii=False))
            out.append({"key": k, "type": v["type"], "ttl": None, "sizeBytes": v["sizeBytes"],
                        "family": _family(k), "preview": preview})
        except HTTPException:
            continue
    return {"pattern": pattern, "count": len(out), "truncated": False, "keys": out,
            "note": "内存降级模式"}


@router.get("/key")
async def key_detail(key: str, user: User = Depends(_admin_user)):
    """键详情：完整值 + 类型 + TTL + 内存占用。"""
    _check_key(key)
    out = _get_value(key)
    out["key"] = key
    out["family"] = _family(key)
    return out


class KeyUpdate(BaseModel):
    key: str
    value: object = Field(..., description="string→str；hash→{字段:值} 或配合 hashField 单字段值；list/set→[str]")
    ttlSeconds: float | None = Field(None, description="null=保留原 TTL；-1=永不过期；>0=新 TTL 秒")
    hashField: str | None = Field(None, description="hash 单字段更新时指定字段名")


@router.put("/key")
async def key_update(body: KeyUpdate, user: User = Depends(_admin_user)):
    """编辑并保存键值（手动更新）。"""
    return _put_value(body.key, body.value, body.ttlSeconds, body.hashField)


class TtlUpdate(BaseModel):
    key: str
    ttlSeconds: float = Field(..., description=">0 新 TTL；-1 永不过期")


@router.post("/key/ttl")
async def key_ttl(body: TtlUpdate, user: User = Depends(_admin_user)):
    """仅更新 TTL。"""
    _check_key(body.key)
    if body.ttlSeconds != -1 and body.ttlSeconds <= 0:
        raise HTTPException(400, "ttlSeconds 需 >0 或 -1（永不过期）")
    if store.backend == "redis":
        try:
            if body.ttlSeconds == -1:
                store._r.persist(body.key)
            else:
                store._r.expire(body.key, int(body.ttlSeconds))
            return {"key": body.key, "ttl": store._r.ttl(body.key)}
        except Exception as e:
            raise HTTPException(502, f"Redis 更新 TTL 失败：{e}")
    return {"key": body.key, "ttl": None,
            "note": "内存降级模式：无 TTL 跟踪，设置不生效"}


@router.delete("/key")
async def key_delete(key: str, user: User = Depends(_admin_user)):
    """删除键。"""
    _delete_key(key)
    return {"key": key, "deleted": True}


# ---- API：Topic 状态（只查我们使用的 topic）----

TOPIC_PATTERNS = ["llmwork:notify:*"]

TOPIC_REGISTRY = [{
    "name": "llmwork:notify:{uid}",
    "kind": "Redis MQ（生产统一走 store.notify）",
    "match": "llmwork:notify:*",
    "purpose": "异步任务完成/失败、工作流结果等 MQ 通知。Redis>=5.0 走 Streams 消费组"
               "（持久化 24h、积压可查、ack 重投 at-least-once）；<5.0 自动降级 Pub/Sub"
               "（即发即失）；无 Redis 降级进程内 PushBus",
    "producers": [
        {"name": "chat 后台任务", "where": "app.execute_chat_run（notify_user=True）",
         "events": ["task_finished", "task_failed"]},
        {"name": "工作流异步执行", "where": "app._run_workflow_bg",
         "events": ["workflow_finished", "workflow_failed"]},
        {"name": "任务启动恢复", "where": "tasks.resume_task → execute_chat_run",
         "events": ["task_finished", "task_failed"]},
    ],
    "consumers": [
        {"name": "MQ 桥接线程", "where": "app lifespan（stream: XREADGROUP 消费组 bridge；"
                                        "pubsub: psubscribe llmwork:notify:* → PushBus）"},
        {"name": "前端 SSE 连接", "where": "/api/events（每个打开的对话页标签 = PushBus 一条订阅）"},
    ],
}]

_SCHEDULER_PRODUCER = {
    "name": "定时任务触发", "where": "scheduler._run_due → push_bus.publish（直连进程内总线，不经 Redis）",
    "events": ["proactive"],
}


@router.get("/topics")
async def topics(user: User = Depends(_admin_user)):
    """我们使用的 topic 状态：MQ 模式、生产者/消费者登记、实时状态、最近消息。"""
    live_channels = []
    num_pat = 0
    if store.backend == "redis":
        try:
            chs = store._r.execute_command("PUBSUB", "CHANNELS", "llmwork:*")
            if chs:
                subs = store._r.execute_command("PUBSUB", "NUMSUB", *chs)
                live_channels = [{"channel": chs[i], "subscribers": subs[i + 1]}
                                 for i in range(0, len(subs), 2)]
            num_pat = int(store._r.execute_command("PUBSUB", "NUMPAT") or 0)
        except Exception as e:
            live_channels = [{"error": str(e)[:120]}]

    bridge = dict(scheduler.mq_bridge_state)
    # 健康判定：stream 模式看桥接线程是否在消费；pubsub 模式还要有 psubscribe 注册
    if store.backend == "redis":
        if store.mq_mode == "stream":
            bridge["healthy"] = bool(bridge.get("running"))
        else:
            bridge["patternSubscriptions"] = num_pat
            bridge["healthy"] = num_pat >= 1 and bridge.get("running")

    # 最近消息：stream 模式用真实持久化历史（XRANGE），pubsub/bus 模式用生产侧环形日志
    stream = store.stream_info() if store.mq_mode == "stream" else None
    if stream and stream.get("recent") is not None:
        recent = stream["recent"]
    else:
        recent = list(reversed(list(store.notify_log)))

    reg = [dict(t) for t in TOPIC_REGISTRY]
    # 定时任务是直连 PushBus 的特殊生产者，单独标注
    reg[0]["producersExtra"] = [_SCHEDULER_PRODUCER]
    bus_subs = scheduler.push_bus.snapshot()

    return {
        "backend": store.backend,
        "mqMode": store.mq_mode,                       # stream | pubsub | bus
        "redisVersion": store.redis_version,
        "minStreamVersion": "5.0",                     # Streams 最低要求（评估降级用）
        "patterns": TOPIC_PATTERNS,
        "topics": reg,
        "stream": stream,                              # stream 模式：长度/pending/消费者/历史
        "live": {
            "channels": live_channels,                 # pubsub 模式的实时频道订阅
            "numPat": num_pat,
        },
        "bridge": bridge,
        "pushBus": {
            "subscribers": bus_subs,
            "totalSubscribers": sum(bus_subs.values()),
            "delivered": scheduler.push_bus.delivered,
            "dropped": scheduler.push_bus.dropped,
        },
        "notifyStats": dict(store.notify_stats),
        "recentMessages": recent,
        "note": ("stream 模式：消息持久化在 Redis Stream（TTL 24h / maxlen 2000），"
                 "此处历史为 XRANGE 真实回放，未 ack 的消息由桥接重启后领回重投"
                 if store.mq_mode == "stream" else
                 "Pub/Sub 即发即失不落盘：消息状态展示生产侧最近 100 条环形日志与计数，非历史堆积"),
    }
