"""定时任务与主动触达（heartbeat / 主动推送）。

- 任务注册：interval（每 N 秒）或 daily（每天 HH:MM）。
- 到点执行 prompt（走模型生成内容），把结果推送给订阅该用户的 SSE 连接。
- 推送总线：user_id -> list[asyncio.Queue]，/api/events 长连接订阅。
- 任务定义持久化到 .traces/schedules.json，重启后恢复。
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Any

from gateway import GatewayError, chat_once
from logging_setup import get_logger

log = get_logger(__name__)  # scheduler

_SCHED_FILE = Path(__file__).parent / ".traces" / "schedules.json"


@dataclass
class Schedule:
    id: str
    owner: str
    name: str
    prompt: str
    kind: str = "interval"       # interval | daily
    interval_s: int = 60
    daily_hhmm: str = "09:00"
    enabled: bool = True
    last_run: float = 0.0
    run_count: int = 0


class PushBus:
    """按用户订阅的主动消息推送总线。"""

    def __init__(self):
        self._subs: dict[str, list[asyncio.Queue]] = {}
        # 观测计数（管理页 Topic 状态用；进程内，重启清零）
        self.delivered = 0   # 累计投递到订阅者队列的消息数
        self.dropped = 0     # 投递失败（队列满/异常）次数

    def subscribe(self, user_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subs.setdefault(user_id, []).append(q)
        return q

    def unsubscribe(self, user_id: str, q: asyncio.Queue):
        subs = self._subs.get(user_id, [])
        if q in subs:
            subs.remove(q)

    def snapshot(self) -> dict:
        """当前订阅情况快照（SSE 消费者 = 每条订阅一个浏览器标签页）。"""
        return {uid: len(qlist) for uid, qlist in self._subs.items() if qlist}

    def publish(self, user_id: str, payload: dict):
        for q in list(self._subs.get(user_id, [])):
            try:
                q.put_nowait(payload)
                self.delivered += 1
            except Exception:
                self.dropped += 1


push_bus = PushBus()

# MQ 桥接状态（app lifespan 的桥接线程维护；Redis 模式下 llmwork:notify:* → PushBus）
# mode: stream（>=5.0 消费组）/ pubsub（<5.0 降级）
mq_bridge_state = {"running": False, "started": 0.0, "messages": 0, "mode": ""}
_schedules: dict[str, Schedule] = {}
_scheduler_task: asyncio.Task | None = None


def _load():
    global _schedules
    if _SCHED_FILE.exists():
        try:
            for d in json.loads(_SCHED_FILE.read_text(encoding="utf-8")):
                s = Schedule(**d)
                _schedules[s.id] = s
        except Exception:
            pass


def _save():
    if not _SCHED_FILE.parent.exists():
        _SCHED_FILE.parent.mkdir()
    _SCHED_FILE.write_text(
        json.dumps([asdict(s) for s in _schedules.values()], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def add(payload: dict, owner: str) -> Schedule:
    s = Schedule(
        id="sched-" + uuid.uuid4().hex[:10],
        owner=owner,
        name=payload.get("name", "定时任务"),
        prompt=payload.get("prompt", "说一句话"),
        kind=payload.get("kind", "interval"),
        interval_s=int(payload.get("interval_s", 60)),
        daily_hhmm=payload.get("daily_hhmm", "09:00"),
        enabled=True,
    )
    _schedules[s.id] = s
    _save()
    return s


def list_schedules(owner: str) -> list[dict]:
    return [asdict(s) for s in _schedules.values() if s.owner == owner]


def remove(sched_id: str, owner: str) -> bool:
    s = _schedules.get(sched_id)
    if s and s.owner == owner:
        _schedules.pop(sched_id, None)
        _save()
        return True
    return False


def toggle(sched_id: str, owner: str) -> dict | None:
    s = _schedules.get(sched_id)
    if not s or s.owner != owner:
        return None
    s.enabled = not s.enabled
    _save()
    return asdict(s)


def _due(s: Schedule, now: datetime) -> bool:
    ts = time.time()
    if ts - s.last_run < 5:  # 防抖：最小间隔 5 秒
        return False
    if s.kind == "interval":
        return ts - s.last_run >= s.interval_s if s.last_run else True
    if s.kind == "daily":
        try:
            hh, mm = map(int, s.daily_hhmm.split(":"))
        except Exception:
            return False
        due_today = now.hour == hh and now.minute == mm
        # 用 last_run 防止同一分钟重复触发
        last = datetime.fromtimestamp(s.last_run) if s.last_run else None
        return due_today and (last is None or last.date() != now.date())
    return False


async def _execute(s: Schedule):
    """执行一次任务：调用模型生成内容，推送给订阅者。"""
    log.info("定时任务开始执行 id=%s name=%s owner=%s prompt=%.60s", s.id, s.name, s.owner, s.prompt)
    try:
        msg = await chat_once(
            "deepseek",
            [{"role": "user", "content": s.prompt}],
            temperature=0.7,
            timeout=30,
        )
        content = msg.get("content", "") or "（无内容）"
    except (GatewayError, Exception) as e:
        log.error("定时任务执行失败 id=%s name=%s: %s", s.id, s.name, e)
        content = f"任务执行失败：{str(e)[:100]}"
    s.last_run = time.time()
    s.run_count += 1
    _save()
    push_bus.publish(s.owner, {
        "type": "proactive",
        "scheduleId": s.id,
        "name": s.name,
        "content": content,
        "ts": s.last_run,
    })


async def _loop():
    """调度器主循环：每秒检查一次到期任务。"""
    while True:
        try:
            now = datetime.now()
            for s in list(_schedules.values()):
                if not s.enabled:
                    continue
                if _due(s, now):
                    asyncio.create_task(_execute(s))
        except Exception:
            pass
        await asyncio.sleep(1)


def start_scheduler():
    global _scheduler_task
    if _scheduler_task is None or _scheduler_task.done():
        _load()
        _scheduler_task = asyncio.create_task(_loop())


def stop_scheduler():
    global _scheduler_task
    if _scheduler_task and not _scheduler_task.done():
        _scheduler_task.cancel()
        _scheduler_task = None
