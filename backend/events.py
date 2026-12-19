"""AG-UI 1.0 风格事件定义与 SSE 编码器。

前端只认这套事件契约，后端 Agent 框架可替换。事件命名对齐 AG-UI 规范：
RUN / TEXT_MESSAGE / TOOL_CALL / STATE / ACTIVITY / CUSTOM。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any


class EventType:
    RUN_STARTED = "RUN_STARTED"
    RUN_FINISHED = "RUN_FINISHED"
    RUN_ERROR = "RUN_ERROR"
    TEXT_MESSAGE_START = "TEXT_MESSAGE_START"
    TEXT_MESSAGE_CONTENT = "TEXT_MESSAGE_CONTENT"
    TEXT_MESSAGE_END = "TEXT_MESSAGE_END"
    TOOL_CALL_START = "TOOL_CALL_START"
    TOOL_CALL_ARGS = "TOOL_CALL_ARGS"
    TOOL_CALL_END = "TOOL_CALL_END"
    TOOL_CALL_RESULT = "TOOL_CALL_RESULT"
    STATE_SNAPSHOT = "STATE_SNAPSHOT"
    STATE_DELTA = "STATE_DELTA"
    CUSTOM = "CUSTOM"


@dataclass
class Event:
    type: str
    timestamp: str = ""
    raw_event: dict[str, Any] = field(default_factory=dict)

    def to_sse(self) -> str:
        payload = asdict(self)
        # 拍平 raw_event，让前端拿到扁平结构
        payload.update(self.raw_event)
        payload.pop("raw_event", None)
        payload = {k: v for k, v in payload.items() if v not in (None, "", {})}
        return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


class SSEEncoder:
    """把事件对象编码成 SSE 文本帧。"""

    @staticmethod
    def encode(event: Event) -> str:
        return event.to_sse()

    @staticmethod
    def comment(text: str) -> str:
        return f": {text}\n\n"

    @staticmethod
    def done() -> str:
        return "data: [DONE]\n\n"


def run_started(thread_id: str, run_id: str) -> Event:
    return Event(EventType.RUN_STARTED, raw_event={"threadId": thread_id, "runId": run_id})


def run_finished(thread_id: str, run_id: str) -> Event:
    return Event(EventType.RUN_FINISHED, raw_event={"threadId": thread_id, "runId": run_id})


def run_error(thread_id: str, run_id: str, message: str) -> Event:
    return Event(EventType.RUN_ERROR, raw_event={"threadId": thread_id, "runId": run_id, "message": message})


def text_start(message_id: str, role: str = "assistant") -> Event:
    return Event(EventType.TEXT_MESSAGE_START, raw_event={"messageId": message_id, "role": role})


def text_content(message_id: str, delta: str) -> Event:
    return Event(EventType.TEXT_MESSAGE_CONTENT, raw_event={"messageId": message_id, "delta": delta})


def text_end(message_id: str) -> Event:
    return Event(EventType.TEXT_MESSAGE_END, raw_event={"messageId": message_id})


def tool_start(tool_call_id: str, name: str) -> Event:
    return Event(EventType.TOOL_CALL_START, raw_event={"toolCallId": tool_call_id, "toolCallName": name})


def tool_args(tool_call_id: str, delta: str) -> Event:
    return Event(EventType.TOOL_CALL_ARGS, raw_event={"toolCallId": tool_call_id, "delta": delta})


def tool_end(tool_call_id: str) -> Event:
    return Event(EventType.TOOL_CALL_END, raw_event={"toolCallId": tool_call_id})


def tool_result(tool_call_id: str, message_id: str, content: str) -> Event:
    return Event(
        EventType.TOOL_CALL_RESULT,
        raw_event={"toolCallId": tool_call_id, "messageId": message_id, "content": content},
    )


def custom(name: str, value: Any) -> Event:
    return Event(EventType.CUSTOM, raw_event={"name": name, "value": value})


def state_snapshot(state: dict[str, Any]) -> Event:
    return Event(EventType.STATE_SNAPSHOT, raw_event={"snapshot": state})
