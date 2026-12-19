"""流式可恢复（AG-UI Resumable Streams）。

思路：把"Agent 执行"与"SSE 推送"解耦——
- 一轮 run 的事件先写入有序号的环形缓冲（RunBuffer），执行完标记 done。
- 前端断线后带 Last-Event-ID 重连，服务端只回放 id 之后的事件，不重跑 Agent。
- 这样长任务断线不丢事件，也不会重复调用模型/工具。

生产可把内存缓冲换成 Redis Stream，接口不变。
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class BufferedEvent:
    seq: int
    frame: str  # 完整 SSE 帧（含 id: 行）


@dataclass
class RunBuffer:
    run_id: str
    owner: str = "anonymous"
    events: deque[BufferedEvent] = field(default_factory=lambda: deque(maxlen=2000))
    done: bool = False
    created_at: float = field(default_factory=time.time)
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    def append(self, frame_body: str) -> int:
        """追加一帧，frame_body 是不含 id 行的原始 data 帧。seq 从 1 递增。"""
        seq = (self.events[-1].seq + 1) if self.events else 1
        frame = f"id: {seq}\n{frame_body}"
        self.events.append(BufferedEvent(seq=seq, frame=frame))
        return seq

    def mark_done(self):
        self.done = True

    def since(self, last_seq: int) -> list[BufferedEvent]:
        return [e for e in self.events if e.seq > last_seq]


class RunStore:
    """run_id -> RunBuffer 的注册表，带 TTL 清理。"""

    def __init__(self, ttl: float = 1800.0):
        self._runs: dict[str, RunBuffer] = {}
        self._ttl = ttl

    def create(self, run_id: str, owner: str = "anonymous") -> RunBuffer:
        self._evict_expired()
        buf = RunBuffer(run_id=run_id, owner=owner)
        self._runs[run_id] = buf
        return buf

    def get(self, run_id: str) -> RunBuffer | None:
        buf = self._runs.get(run_id)
        if buf and time.time() - buf.created_at > self._ttl:
            self._runs.pop(run_id, None)
            return None
        return buf

    def _evict_expired(self):
        now = time.time()
        stale = [k for k, b in self._runs.items() if now - b.created_at > self._ttl]
        for k in stale:
            self._runs.pop(k, None)

    def __contains__(self, run_id: str) -> bool:
        return self.get(run_id) is not None
