"""编排器：意图路由 → Agent 执行 → 工具循环 → 人工确认，全程 AG-UI 事件流。

这就是文档里"Agent 编排与路由"层的实现。前后端只认 AG-UI 事件，
未来可把这里替换成 LangGraph/PydanticAI 而不动前端。
"""
from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator

from config import AGENTS
from events import (
    Event, custom, run_error, run_finished, run_started, state_snapshot,
    text_content, text_end, text_start, tool_args, tool_end, tool_result, tool_start,
)
from gateway import GatewayError, chat_stream
from intent import route
from tools import execute, needs_confirmation, tools_for_agent

# run_id -> 人工确认的可等待信号
_confirm_waiters: dict[str, asyncio.Future] = {}
# run_id -> 已收集的用户确认结果列表
_confirm_responses: dict[str, list[dict]] = {}


def submit_confirmation(run_id: str, tool_call_id: str, approved: bool):
    """前端提交人工确认结果，唤醒暂停的编排流程。

    注意竞态：前端可能在编排器创建等待 future 之前就提交（yield 会暂停生成器），
    因此先把结果落到 _confirm_responses，再唤醒已存在的 future。
    """
    responses = _confirm_responses.setdefault(run_id, [])
    responses.append({"tool_call_id": tool_call_id, "approved": approved})
    fut = _confirm_waiters.get(run_id)
    if fut and not fut.done():
        fut.set_result(True)


async def _wait_for_confirmation(run_id: str, tool_call_id: str, timeout: float = 120.0) -> bool:
    # 若结果已提前到达（竞态窗口），直接返回，不进入等待
    existing = next(
        (a for a in _confirm_responses.get(run_id, []) if a["tool_call_id"] == tool_call_id),
        None,
    )
    if existing is not None:
        return existing["approved"]

    fut = asyncio.get_event_loop().create_future()
    _confirm_waiters[run_id] = fut
    try:
        await asyncio.wait_for(fut, timeout=timeout)
        return True
    except asyncio.TimeoutError:
        return False
    finally:
        _confirm_waiters.pop(run_id, None)


def _message_id() -> str:
    return "msg-" + uuid.uuid4().hex[:12]


def _tool_call_id() -> str:
    return "call-" + uuid.uuid4().hex[:12]


async def run_agent(
    user_message: str,
    history: list[dict] | None = None,
    thread_id: str = "default",
    provider: str | None = None,
    model: str | None = None,
) -> AsyncIterator[Event]:
    """主入口：产出 AG-UI 事件流。"""
    run_id = "run-" + uuid.uuid4().hex[:12]
    _confirm_responses.pop(run_id, None)

    yield run_started(thread_id, run_id)
    yield state_snapshot({"phase": "routing", "threadId": thread_id})

    # 1) 意图路由
    intent = await route(user_message, history)
    agent = AGENTS.get(intent["agent_id"], AGENTS["general"])
    yield custom("intent", intent)
    yield custom("agent", {"id": agent.id, "name": agent.name})
    yield state_snapshot({"phase": "agent_selected", "agent": agent.id})

    use_provider = provider or agent.preferred_provider
    tools = tools_for_agent(agent.tools)

    # 2) 组装消息
    messages: list[dict] = [{"role": "system", "content": agent.system_prompt}]
    for h in (history or [])[-12:]:
        messages.append({"role": h["role"], "content": str(h.get("content", ""))})
    messages.append({"role": "user", "content": user_message})

    # 3) Agent 执行循环（含工具调用）
    max_rounds = 4
    for _round in range(max_rounds):
        assistant_text = ""
        text_msg_id = ""
        tool_calls: dict[int, dict] = {}
        finish_reason = None

        try:
            stream = chat_stream(use_provider, messages, model, tools or None)
            async for chunk in stream:
                kind = chunk["kind"]
                if kind in ("text", "reasoning"):
                    if not text_msg_id:
                        text_msg_id = _message_id()
                        yield text_start(text_msg_id)
                    delta = chunk["delta"]
                    assistant_text += delta
                    yield text_content(text_msg_id, delta)
                elif kind == "tool_call_start":
                    idx = chunk["index"]
                    tool_calls.setdefault(idx, {"id": chunk["id"], "name": chunk["name"], "args": ""})
                    yield tool_start(chunk["id"], chunk["name"])
                elif kind == "tool_call_args":
                    idx = chunk["index"]
                    tc = tool_calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                    tc["args"] += chunk["delta"]
                    if tc["id"]:
                        yield tool_args(tc["id"], chunk["delta"])
                elif kind == "finish":
                    finish_reason = chunk["reason"]
        except GatewayError as e:
            yield run_error(thread_id, run_id, str(e))
            yield run_finished(thread_id, run_id)
            return

        if text_msg_id:
            yield text_end(text_msg_id)

        # 没有工具调用 → 结束
        if finish_reason != "tool_calls" or not tool_calls:
            yield run_finished(thread_id, run_id)
            return

        # 4) 处理工具调用，收集本轮每条工具的结果
        tool_msg: dict = {
            "role": "assistant",
            "content": assistant_text or None,
            "tool_calls": [],
        }
        results_for_next_round: list[tuple[str, str]] = []

        for idx in sorted(tool_calls):
            tc = tool_calls[idx]
            name = tc["name"]
            call_id = tc["id"] or _tool_call_id()
            try:
                arguments = json.loads(tc["args"] or "{}")
            except json.JSONDecodeError:
                arguments = {}

            tool_msg["tool_calls"].append({
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": tc["args"] or "{}"},
            })
            yield tool_end(call_id)

            # 人工确认：暂停流，等待前端批准
            if needs_confirmation(name):
                yield custom("confirmation_required", {
                    "runId": run_id,
                    "toolCallId": call_id,
                    "tool": name,
                    "arguments": arguments,
                    "preview": f"即将执行 {name}({json.dumps(arguments, ensure_ascii=False)[:120]})",
                })
                ok = await _wait_for_confirmation(run_id, call_id)
                answers = _confirm_responses.get(run_id, [])
                answer = next((a for a in answers if a["tool_call_id"] == call_id), None)
                approved = bool(ok and answer and answer["approved"])
                if not approved:
                    result = "用户拒绝了此工具调用，请说明已取消，不要编造结果。"
                    yield custom("confirmation_result", {"toolCallId": call_id, "approved": False})
                else:
                    result = execute(name, arguments)
                    yield custom("confirmation_result", {"toolCallId": call_id, "approved": True})
            else:
                result = execute(name, arguments)

            yield tool_result(call_id, _message_id(), result)
            results_for_next_round.append((call_id, result))

        messages.append(tool_msg)
        for call_id, result in results_for_next_round:
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result})

    yield run_error(thread_id, run_id, "Agent 执行超过最大轮次")
    yield run_finished(thread_id, run_id)
