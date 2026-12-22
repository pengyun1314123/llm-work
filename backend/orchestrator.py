"""编排器：意图路由 → Agent 执行 → 工具循环 → 人工确认，全程 AG-UI 事件流。

这就是文档里"Agent 编排与路由"层的实现。前后端只认 AG-UI 事件，
未来可把这里替换成 LangGraph/PydanticAI 而不动前端。
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator

from config import AGENTS, PROVIDERS
from events import (
    Event, custom, run_error, run_finished, run_started, state_snapshot,
    text_content, text_end, text_start, tool_args, tool_end, tool_result, tool_start,
)
from gateway import GatewayError, chat_stream
from intent import route
from logging_setup import get_logger
from tools import execute, needs_confirmation, tools_for_agent
from mcp_client import MCPBridge
from observability import Tracer
from a2a import delegate_tool_def, CARDS
from a2ui import render_ui_tool_def, validate_component
from routing_policy import select_model, estimate_tokens, estimate_cost, record_cost
from rag import rag_search_tool_def, list_titles as rag_list_titles, bound_kb_ids as rag_bound_kbs
from rag import search_hybrid as rag_search_hybrid, should_retrieve as rag_should_retrieve
from vision import describe_stream
from plugins import enabled_prompt_addons
import dataset as dataset_collector

log = get_logger(__name__)  # orchestrator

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


def make_executor(bridges: dict[str, MCPBridge], mcp_tool_names: set[str]):
    """返回一个工具执行器：MCP 工具走协议（按服务路由），其余走内置。"""
    async def exec_tool(name: str, arguments: dict) -> str:
        b = bridges.get(name)
        if b:
            try:
                return await b.call(name, arguments)
            except Exception as e:
                return f"MCP 工具调用失败：{e}"
        return execute(name, arguments)
    return exec_tool


async def _close_bridges(bridges: dict[str, MCPBridge]):
    for b in bridges.values():
        try:
            await b.close()
        except Exception:
            pass


async def run_agent(
    user_message: str,
    history: list[dict] | None = None,
    thread_id: str = "default",
    provider: str | None = None,
    model: str | None = None,
    user_id: str = "anonymous",
    memories: list[str] | None = None,
    episodic_summaries: list[dict] | None = None,
    clarification: str | None = None,
    on_memory_write=None,
    force_agent_id: str | None = None,
    run_id: str | None = None,
    auto_model: bool = False,
    image: str | None = None,
    _delegation_depth: int = 0,
) -> AsyncIterator[Event]:
    """主入口：产出 AG-UI 事件流。run_id 可由外部指定（断点续传/人工确认需要稳定 ID）。"""
    run_id = run_id or "run-" + uuid.uuid4().hex[:12]
    if _delegation_depth == 0:
        _confirm_responses.pop(run_id, None)
    log.info(
        "Agent 编排开始 runId=%s user=%s thread=%s depth=%d force_agent=%s auto_model=%s image=%s msg=%.100s",
        run_id, user_id, thread_id, _delegation_depth, force_agent_id, auto_model,
        "有" if image else "无", user_message,
    )

    yield run_started(thread_id, run_id)

    # 多模态分支：带图片时走视觉模型，产出与其他分支一致的文本事件
    if image and _delegation_depth == 0:
        yield custom("intent", {"agent_id": "vision", "confidence": 1.0, "reason": "图片理解"})
        yield custom("agent", {"id": "vision", "name": "视觉助手"})
        yield state_snapshot({"phase": "vision", "model": "glm-4v-flash"})
        msg_id = _message_id()
        acc = ""
        yield text_start(msg_id)
        try:
            async for delta in describe_stream(image, user_message or "描述这张图片"):
                acc += delta
                yield text_content(msg_id, delta)
        except Exception as e:
            yield run_error(thread_id, run_id, f"图片理解失败：{e}")
        yield text_end(msg_id)
        yield run_finished(thread_id, run_id)
        return

    yield state_snapshot({"phase": "routing", "threadId": thread_id})

    tracer = Tracer(trace_id=run_id.replace("run-", ""))
    tool_trace_buf: list[dict] = []

    def finish_trace(status: str = "OK", agent_id: str = "", user_id_val: str = ""):
        for t in tool_trace_buf:
            tracer.spans.append({
                "span_id": uuid.uuid4().hex[:16], "trace_id": tracer.trace_id, "name": f"tool:{t['tool']}",
                "start": round(time.time(), 3), "duration_ms": 0,
                "attributes": {"tool": t["tool"], "result": t["result"]}, "status": "OK",
            })
        rec = tracer.finish(status=status, agent=agent_id, user_id=user_id_val, thread_id=thread_id)
        return rec

    # 1) 意图路由（带 span）；委派时强制指定目标 Agent
    if force_agent_id:
        intent = {"agent_id": force_agent_id, "confidence": 1.0, "reason": "指定 Agent（跳过意图路由）"}
        log.info("意图路由（强制指定）runId=%s agent=%s", run_id, force_agent_id)
    else:
        with tracer.span("intent_classification", input_message=user_message[:100]):
            intent = await route(user_message, history)
    agent = AGENTS.get(intent["agent_id"], AGENTS["general"])
    log.info(
        "意图路由完成 runId=%s agent=%s confidence=%s reason=%s",
        run_id, intent["agent_id"], intent.get("confidence"), intent.get("reason"),
    )
    yield custom("intent", intent)
    yield custom("agent", {"id": agent.id, "name": agent.name})
    yield state_snapshot({"phase": "agent_selected", "agent": agent.id})

    # 1.5) RAG 门控：仅当 Agent 启用 RAG 且本轮与知识库主题相关时，才挂载 rag_search 工具
    rag_gate: dict = {"enabled": False, "reason": "未启用 RAG", "topScore": 0.0}
    if agent.use_rag:
        try:
            rag_gate = await asyncio.to_thread(rag_should_retrieve, user_id, user_message)
        except Exception as e:
            log.warning("RAG 门控失败（跳过检索）user=%s: %s", user_id, e)
            rag_gate = {"enabled": False, "reason": "门控异常", "topScore": 0.0}
        rag_enabled = bool(rag_gate.get("enabled"))
        yield custom("rag_gate", rag_gate)
        log.info("RAG 门控 runId=%s user=%s enabled=%s reason=%s top=%.3f",
                 run_id, user_id, rag_enabled, rag_gate.get("reason", ""), rag_gate.get("topScore", 0.0))
    else:
        rag_enabled = False

    use_provider = provider or agent.preferred_provider
    use_model = model or agent.preferred_model or None
    # 智能选模：未显式指定模型且 Agent 未配首选模型时，按复杂度自动选（auto_model 由 app 层开启）
    if auto_model and not provider and not use_model and _delegation_depth == 0:
        decision = select_model(user_message, len(history or []))
        use_provider = decision["provider"]
        use_model = decision["model"]
        log.info("智能选模 runId=%s provider=%s model=%s 依据=%s", run_id, use_provider, use_model, decision.get("reason", ""))
        yield custom("model_selected", decision)
    tools = tools_for_agent(agent.tools)
    if agent.can_delegate:
        tools = tools + [delegate_tool_def()]
    if agent.use_a2ui:
        tools = tools + [render_ui_tool_def()]
    if rag_enabled:
        tools = tools + [rag_search_tool_def()]

    # 挂载 MCP 外部工具（失败降级：仅用内置工具）。支持多服务，按工具名路由到对应服务。
    from registry import servers_for_agent
    bridges: dict[str, MCPBridge] = {}  # tool_name -> bridge
    mcp_tool_names: set[str] = set()
    mcp_defs: list[dict] = []
    if agent.use_mcp:
        for srv in servers_for_agent(agent):
            srv_d = srv.safe_dict() if hasattr(srv, "safe_dict") else srv
            try:
                b = MCPBridge(srv_d)
                defs = await b.connect()
                for d_ in defs:
                    bridges[d_["function"]["name"]] = b
                mcp_defs += defs
            except Exception as e:
                log.warning("MCP 服务连接失败（跳过该服务）name=%s: %s", srv_d.get("name", "?"), e)
        if mcp_defs:
            mcp_tool_names = {d["function"]["name"] for d in mcp_defs}
            tools = tools + mcp_defs
            log.info("MCP 工具挂载完成 runId=%s services=%s tools=%s", run_id,
                     [b._server.get("name", "?") for b in set(bridges.values())], sorted(mcp_tool_names))
            yield state_snapshot({"phase": "mcp_connected", "tools": sorted(mcp_tool_names)})

    exec_tool = make_executor(bridges, mcp_tool_names)

    async def delegate(target_id: str, task: str) -> str:
        """A2A 委派：递归调用目标 Agent，收集其文本输出作为结果。"""
        if target_id not in AGENTS or _delegation_depth >= 2:
            log.warning("A2A 委派拒绝 from=%s target=%s depth=%d", agent.id, target_id, _delegation_depth)
            return f"无法委派给 {target_id}（不存在或层级过深）"
        log.info("A2A 委派开始 from=%s to=%s task=%.100s", agent.id, target_id, task)
        yield_note = {"delegated_to": target_id, "from": agent.id, "task": task[:100]}
        # 通过自定义事件通知前端发生了委派
        sub_text = ""
        async for ev in run_agent(
            user_message=task,
            history=[],
            thread_id=thread_id,
            provider=provider,
            user_id=user_id,
            force_agent_id=target_id,
            _delegation_depth=_delegation_depth + 1,
        ):
            if ev.type == "TEXT_MESSAGE_CONTENT":
                sub_text += ev.raw_event.get("delta", "")
        return sub_text or "子 Agent 未返回文本"

    # 2) 组装消息（注入已启用插件的 prompt 增量 + 长期记忆）
    system_prompt = agent.system_prompt
    addons = await asyncio.to_thread(enabled_prompt_addons, user_id)
    if addons:
        system_prompt += "\n\n[已启用插件能力]\n" + "\n".join(addons)
        yield custom("plugins_loaded", {"count": len(addons)})
    if memories:
        mem_block = "\n".join(f"- {m}" for m in memories)
        system_prompt += (f"\n\n以下是关于该用户的已知记忆，请酌情参考：\n{mem_block}"
                          "\n（注：以上为历史画像，若与用户当前对话冲突，以当前对话为准。）")
        yield custom("memory_loaded", {"count": len(memories), "items": memories[:5]})
    if episodic_summaries:
        epi_lines = []
        for e in episodic_summaries:
            s = e.get("summary", "")
            if not s:
                continue
            tag = "主题" if e.get("level") == "L2" else "对话"
            epi_lines.append(f"- [{tag}] {s}")
        if epi_lines:
            system_prompt += (
                "\n\n以下是你与该用户过往对话的分层经历摘要（L1 对话片段 / L2 主题归纳，"
                "仅供回溯上下文，不代表用户当前立场或长期画像，与当前对话冲突时以当前对话为准）：\n"
                + "\n".join(epi_lines)
            )
            yield custom("episodic_loaded", {"count": len(episodic_summaries), "items": episodic_summaries})
    if clarification:
        system_prompt += "\n\n" + clarification
    # 知识库清单注入：仅在门控判定本轮相关时注入，且措辞收紧为「主题明确相关才检索」
    if rag_enabled:
        try:
            kb = await asyncio.to_thread(rag_list_titles, user_id)
            bound = await asyncio.to_thread(rag_bound_kbs, user_id)
            kb_titles = "、".join(f"《{t}》({n}段)" for t, n in kb["titles"].items())
            remote_names = "、".join(f"「智谱:{b['name']}」" for b in bound)
            if kb["count"] or remote_names:
                parts = [p for p in (
                    f"本地文档：{kb_titles}" if kb["count"] else "",
                    f"远端知识库：{remote_names}" if remote_names else "",
                ) if p]
                system_prompt += (
                    f"\n\n[用户知识库] 共 {kb['count']} 个本地片段。{'；'.join(parts)}。"
                    "仅当问题明确涉及上述文档或知识库的具体主题（如文档标题、专有名词、"
                    "人物/项目/数据等）时，才调用 rag_search 检索并基于检索结果回答"
                    "（结果标注本地/远端来源）；与这些主题无关的闲聊、常识或通用问题"
                    "请直接回答，不要调用检索。"
                )
                yield custom("kb_loaded", {
                    "chunks": kb["count"],
                    "titles": list(kb["titles"].keys()),
                    "remote": [b["name"] for b in bound],
                })
        except Exception as e:
            log.warning("知识库清单读取失败（跳过注入）userId=%s: %s", user_id, e)
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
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
        usage: dict = {}

        _llm_start = time.time()
        try:
            stream = chat_stream(use_provider, messages, use_model, tools or None)
            async for chunk in stream:
                kind = chunk["kind"]
                if kind == "usage":
                    usage = chunk["usage"]
                elif kind in ("text", "reasoning"):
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
            # 记录 LLM span
            log.debug("LLM 第 %d 轮完成 runId=%s agent=%s provider=%s model=%s 输出字符=%d finish=%s 耗时=%.1fs",
                      _round + 1, run_id, agent.id, use_provider, use_model or "default",
                      len(assistant_text), finish_reason, time.time() - _llm_start)
            tracer.spans.append({
                "span_id": uuid.uuid4().hex[:16], "trace_id": tracer.trace_id, "name": "llm_call",
                "start": round(_llm_start, 3),
                "duration_ms": round((time.time() - _llm_start) * 1000, 1),
                "attributes": {"provider": use_provider, "model": use_model or "default", "round": _round + 1,
                               "output_chars": len(assistant_text), "finish_reason": finish_reason},
                "status": "OK",
            })
        except GatewayError as e:
            log.error("LLM 调用失败 runId=%s agent=%s provider=%s model=%s: %s", run_id, agent.id, use_provider, use_model or "default", e)
            finish_trace(status="ERROR", agent_id=agent.id, user_id_val=user_id)
            # 数据采集（错误轮次落盘供 M2 剔除；best-effort 不影响主链路）
            dataset_collector.capture_run(
                run_id=run_id, user_id=user_id, thread_id=thread_id, agent_id=agent.id,
                provider=use_provider, model=use_model or PROVIDERS[use_provider].default_model, status="ERROR",
                messages=messages, intent=intent, auto_model=auto_model, rounds=_round + 1,
            )
            yield run_error(thread_id, run_id, str(e))
            yield run_finished(thread_id, run_id)
            await _close_bridges(bridges)
            return

        if text_msg_id:
            yield text_end(text_msg_id)

        # 没有工具调用 → 结束
        if finish_reason != "tool_calls" or not tool_calls:
            # 记忆写入（best-effort，异步回调由 app 层实现，失败不影响回复）
            if on_memory_write and assistant_text:
                try:
                    wrote = await on_memory_write(user_id, user_message, assistant_text)
                    if wrote:
                        yield custom("memory_saved", {"count": wrote})
                except Exception:
                    pass
            # 成本统计（usage 优先，缺失时按字符估算）
            in_tok = usage.get("prompt_tokens") or usage.get("input_tokens") or estimate_tokens(user_message)
            out_tok = usage.get("completion_tokens") or usage.get("output_tokens") or estimate_tokens(assistant_text)
            cost_rec = estimate_cost(use_provider, use_model or "default", in_tok, out_tok)
            cost_rec.update({"run_id": run_id, "agent": agent.id, "user_id": user_id, "thread_id": thread_id})
            record_cost(cost_rec)
            yield custom("cost", cost_rec)

            # 数据采集（M1）：全量 messages + 最终回复落盘（OpenAI 原生格式，含 tool_calls 历史）
            dataset_collector.capture_run(
                run_id=run_id, user_id=user_id, thread_id=thread_id, agent_id=agent.id,
                provider=use_provider, model=use_model or PROVIDERS[use_provider].default_model, status="OK",
                messages=messages + [{"role": "assistant", "content": assistant_text}],
                intent=intent, auto_model=auto_model, rounds=_round + 1,
                duration_ms=round((time.time() - tracer.trace_start) * 1000, 1),
            )

            finish_trace(agent_id=agent.id, user_id_val=user_id)
            log.info("Agent 编排完成 runId=%s agent=%s provider=%s model=%s 回复长度=%d 轮次=%d", run_id, agent.id, use_provider, use_model or "default", len(assistant_text), _round + 1)
            yield run_finished(thread_id, run_id)
            await _close_bridges(bridges)
            return

        # 4) 处理工具调用，收集本轮每条工具的结果
        tool_msg: dict = {
            "role": "assistant",
            "content": assistant_text or None,
            "tool_calls": [],
        }
        results_for_next_round: list[tuple[str, str]] = []
        tool_results_for_trace: list[dict] = []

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

            # A2UI 生成式 UI：输出声明式组件树，前端受控渲染
            if name == "render_ui":
                component = validate_component(arguments.get("component", {}))
                yield custom("ui_render", {"component": component, "toolCallId": call_id})
                result = "已在界面渲染 UI 组件。"
                yield tool_result(call_id, _message_id(), result)
                results_for_next_round.append((call_id, result))
                tool_results_for_trace.append({"tool": name, "call_id": call_id, "result": result[:120]})
                tool_trace_buf.append({"tool": name, "result": result[:120]})
                continue

            # RAG 知识库检索：本地私有库 + 已绑定智谱远端库（远端失败自动降级）
            if name == "rag_search":
                query = arguments.get("query", "")
                if user_id == "anonymous":
                    # 知识库按账号隔离：匿名会话没有私有知识库。
                    # 明确引导登录，避免模型误报"知识库里没有"（其实数据在用户账号下）。
                    result = (
                        "当前是匿名会话，未挂载任何私有知识库（知识库与长期记忆均按账号隔离）。"
                        "请告诉用户：先在页面右上角点击登录后再提问，"
                        "登录后其账号下导入的文档即可被检索。"
                    )
                    yield custom("rag_results", {"query": query, "count": 0, "anonymous": True})
                    yield tool_result(call_id, _message_id(), result)
                    results_for_next_round.append((call_id, result))
                    tool_results_for_trace.append({"tool": name, "call_id": call_id, "result": result[:120]})
                    tool_trace_buf.append({"tool": name, "result": result[:120]})
                    continue
                hits = await asyncio.to_thread(rag_search_hybrid, user_id, query, 4)
                result = "\n\n".join(
                    f"[资料{i+1}·{h['title']}·{'远端' if h.get('source') == 'remote' else '本地'}·相关度{h['score']}]\n{h['text']}"
                    for i, h in enumerate(hits)
                ) or "知识库中没有检索到相关内容。"
                yield custom("rag_results", {
                    "query": query, "count": len(hits),
                    "scores": [h["score"] for h in hits],
                    "sources": [h.get("source", "local") for h in hits],
                })
                yield tool_result(call_id, _message_id(), result)
                results_for_next_round.append((call_id, result))
                tool_results_for_trace.append({"tool": name, "call_id": call_id, "result": result[:120]})
                tool_trace_buf.append({"tool": name, "result": result[:120]})
                continue

            # A2A 委派：交给子 Agent 执行，通知前端
            if name == "delegate_to_agent":
                target = arguments.get("agent_id", "")
                task = arguments.get("task", "")
                yield custom("agent_delegation", {
                    "from": agent.id, "to": target, "task": task[:150],
                    "targetName": AGENTS.get(target, agent).name,
                })
                with tracer.span("a2a_delegate", target=target, task=task[:80]):
                    result = await delegate(target, task)
                yield tool_result(call_id, _message_id(), result)
                results_for_next_round.append((call_id, result))
                tool_results_for_trace.append({"tool": name, "call_id": call_id, "result": result[:120]})
                tool_trace_buf.append({"tool": name, "result": result[:120]})
                continue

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
                    log.info("人工确认被拒绝 runId=%s tool=%s callId=%s", run_id, name, call_id)
                    yield custom("confirmation_result", {"toolCallId": call_id, "approved": False})
                else:
                    _t_tool = time.time()
                    result = await exec_tool(name, arguments)
                    log.info("工具执行完成（人工批准后）runId=%s tool=%s 耗时=%.1fs result=%.120s", run_id, name, time.time() - _t_tool, result[:120])
                    yield custom("confirmation_result", {"toolCallId": call_id, "approved": True})
            else:
                _t_tool = time.time()
                log.info("工具执行开始 runId=%s tool=%s args=%.150s", run_id, name, json.dumps(arguments, ensure_ascii=False)[:150])
                result = await exec_tool(name, arguments)
                log.info("工具执行完成 runId=%s tool=%s 耗时=%.1fs result=%.120s", run_id, name, time.time() - _t_tool, result[:120])

            yield tool_result(call_id, _message_id(), result)
            results_for_next_round.append((call_id, result))
            tool_results_for_trace.append({"tool": name, "call_id": call_id, "result": result[:120]})
            tool_trace_buf.append({"tool": name, "result": result[:120]})

        messages.append(tool_msg)
        for call_id, result in results_for_next_round:
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result})

    dataset_collector.capture_run(
        run_id=run_id, user_id=user_id, thread_id=thread_id, agent_id=agent.id,
        provider=use_provider, model=use_model or PROVIDERS[use_provider].default_model, status="MAX_ROUNDS",
        messages=messages, intent=intent, auto_model=auto_model, rounds=max_rounds,
    )
    finish_trace(status="MAX_ROUNDS", agent_id=agent.id, user_id_val=user_id)
    log.warning("Agent 达到最大轮次 %d runId=%s agent=%s", max_rounds, run_id, agent.id)
    yield run_error(thread_id, run_id, "Agent 执行超过最大轮次")
    yield run_finished(thread_id, run_id)
    await _close_bridges(bridges)
