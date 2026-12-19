"""全能 Agent 助理 — 后端服务入口。

启动：~/.local/bin/python3.11 -m uvicorn app:app --host 127.0.0.1 --port 8000
所有 API Key 从环境变量读取（DEEPSEEKAPIKEY / ZAPIKEY），不落盘。
"""
from __future__ import annotations

import os
import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import PROVIDERS, agent_catalog
from events import SSEEncoder, run_error
from logging_setup import setup_logging, get_logger, access_logger, new_request_id, set_request_id, reset_request_id

# 日志初始化必须在最前面：后续模块的 getLogger 会挂到 root 上
setup_logging()
log = get_logger("app")

from gateway import GatewayError, chat_once, provider_ready
from orchestrator import run_agent, submit_confirmation
from memory import search_facts, all_facts, add_fact
from auth import authenticate, issue_token, user_from_header, User
from observability import list_traces, get_trace
from a2a import card_document
from resume import RunStore
from routing_policy import cost_summary
import registry
import rag
import scheduler
import plugins
import workflows
import asyncio
from tools import TOOL_DEFS
from debug import router as debug_router, init_debug

# 用 FastAPI 的 Header 依赖解析 Bearer token
from fastapi import Header, Depends


def current_user(authorization: str | None = Header(default=None)) -> User:
    u = user_from_header(authorization)
    return u or User("anonymous", "anonymous", "")


def scoped_thread_id(user_id: str, thread_id: str) -> str:
    return f"{user_id}::{thread_id}"


# ---- 内存会话存储（演示用；生产可换 Redis）----
@dataclass
class Thread:
    id: str
    messages: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


_threads: dict[str, Thread] = {}
_run_store = RunStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("服务启动：provider=%s", {n: provider_ready(p) for n, p in PROVIDERS.items()})
    # 非交互 shell 不加载 .bash_profile，尝试从其中加载 API Key（仅读取，不写盘）
    for env_name in ("DEEPSEEKAPIKEY", "ZAPIKEY", "DEEPSEEK_API_KEY", "ZHIPU_API_KEY"):
        if os.environ.get(env_name):
            continue
        profile = os.path.expanduser("~/.bash_profile")
        try:
            with open(profile, encoding="utf-8") as f:
                for line in f:
                    if line.startswith(f"export {env_name}="):
                        val = line.split("=", 1)[1].strip().strip('"').strip("'")
                        os.environ.setdefault(env_name, val)
                        break
        except OSError:
            pass
    # 启动定时任务调度器
    scheduler.start_scheduler()
    # 恢复动态注册的自定义 Agent 与 MCP 服务（热插拔，重启不丢）
    n_agents = registry.load_agents()
    n_servers = len([s for s in registry.all_servers() if s["id"] != registry.BUILTIN_SERVER_ID])
    log.info("动态注册恢复：自定义 Agent %d 个，MCP 服务 %d 个", n_agents, n_servers)
    # 长期记忆：账号种子画像初始化（无记忆的账号）+ 遗忘衰减维护
    from memory import seed_all, decay_and_forget
    try:
        seeded = await asyncio.to_thread(seed_all)
        seeded_n = {k: v for k, v in seeded.items() if v}
        log.info("长期记忆初始化（种子播种）：%s", seeded_n if seeded_n else "各账号均已有记忆，跳过")
        await asyncio.to_thread(decay_and_forget)
    except Exception as e:
        log.warning("记忆初始化/衰减失败（不影响服务启动）：%s", e)
    # RAG：知识库为空的账号播种演示文档（让 RAG 触发链路开箱可测，不覆盖已有文档）
    try:
        from rag import seed_demo_docs
        import memory as _mem_mod
        demo_n = {}
        for uid in _mem_mod._SEED_MEMORIES:
            n = await asyncio.to_thread(seed_demo_docs, uid)
            if n:
                demo_n[uid] = n
        log.info("RAG 演示文档播种：%s", demo_n if demo_n else "各账号知识库均已有文档，跳过")
    except Exception as e:
        log.warning("RAG 演示文档播种失败（不影响服务启动）：%s", e)

    async def _memory_decay_loop():
        """每 6 小时执行一次记忆遗忘维护（衰减 + 低权重删除）。"""
        while True:
            await asyncio.sleep(6 * 3600)
            try:
                stats = await asyncio.to_thread(decay_and_forget)
                active = {k: v for k, v in stats.items() if v["decayed"] or v["forgotten"]}
                log.info("记忆遗忘维护：%s", active if active else "无变化")
            except Exception as e:
                log.warning("记忆衰减任务异常：%s", e)

    decay_task = asyncio.create_task(_memory_decay_loop())
    try:
        yield
    finally:
        scheduler.stop_scheduler()
        decay_task.cancel()
        log.info("服务关闭")


app = FastAPI(title="llm-work Agent Assistant", version="0.1.0", lifespan=lifespan)
app.include_router(debug_router)
init_debug(_threads)  # 调试系统读取内存会话存储（短期记忆）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- 访问日志 + request_id 中间件（业内标配：correlation id 贯穿调用链）----
@app.middleware("http")
async def access_log_middleware(request: Request, call_next):
    rid = request.headers.get("x-request-id") or new_request_id()
    token = set_request_id(rid)
    start = time.perf_counter()
    try:
        # 从 Authorization 头解出用户（失败不影响请求），仅用于 access log 标注
        uid = "-"
        auth_header = request.headers.get("authorization")
        if auth_header:
            try:
                u = user_from_header(auth_header)
                uid = u.id if u else "invalid-token"
            except Exception:
                uid = "invalid-token"
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        # SSE 长连接只记连接建立，避免刷屏
        is_sse = response.media_type == "text/event-stream" if hasattr(response, "media_type") else False
        access_logger().info(
            '%s "%s %s" %s %.1fms user=%s%s',
            request.client.host if request.client else "-",
            request.method, request.url.path,
            response.status_code, duration_ms, uid,
            " [sse]" if is_sse else "",
        )
        response.headers["X-Request-Id"] = rid
        if response.status_code >= 500:
            log.error("HTTP %s %s -> %s (耗时 %.1fms)", request.method, request.url.path, response.status_code, duration_ms)
        elif response.status_code >= 400:
            log.warning("HTTP %s %s -> %s (耗时 %.1fms)", request.method, request.url.path, response.status_code, duration_ms)
        return response
    except Exception as e:
        duration_ms = (time.perf_counter() - start) * 1000
        access_logger().info(
            '%s "%s %s" 500 %.1fms user=-', request.client.host if request.client else "-",
            request.method, request.url.path, duration_ms,
        )
        log.exception("请求处理异常 %s %s (耗时 %.1fms): %s", request.method, request.url.path, duration_ms, e)
        raise
    finally:
        reset_request_id(token)


class ChatRequest(BaseModel):
    message: str
    threadId: str | None = None
    provider: str | None = None
    model: str | None = None
    userId: str = "anonymous"
    runId: str | None = None  # 断点续传：传入已有 runId 从 Last-Event-ID 之后回放
    autoModel: bool = False  # 智能选模：按复杂度自动选 provider/model
    image: str | None = None  # 多模态：base64 图片（data URL 或纯 base64）
    agentId: str | None = None  # 指定 Agent 对话（Agent 后台页点击卡片进入）


class MemoryRequest(BaseModel):
    userId: str = "anonymous"
    text: str = ""
    query: str = ""


class ConfirmRequest(BaseModel):
    runId: str
    toolCallId: str
    approved: bool


class RAGIngestRequest(BaseModel):
    text: str
    title: str = ""


class ScheduleRequest(BaseModel):
    name: str = "定时任务"
    prompt: str
    kind: str = "interval"  # interval | daily
    interval_s: int = 60
    daily_hhmm: str = "09:00"


class WorkflowRequest(BaseModel):
    name: str = "未命名工作流"
    nodes: list[dict] = []
    edges: list[dict] = []
    input: str = ""


class LoginRequest(BaseModel):
    username: str
    password: str = ""


class AgentUpsertRequest(BaseModel):
    """A2A Agent Card 语义的自定义 Agent 配置。"""
    id: str = ""
    name: str
    icon: str = "🧩"
    description: str = ""
    system_prompt: str = ""
    tools: list[str] = []
    preferred_provider: str = "deepseek"
    preferred_model: str = ""
    use_mcp: bool = False
    mcp_servers: list[str] = []
    can_delegate: bool = False
    use_a2ui: bool = False
    use_rag: bool = False


class MCPServerRequest(BaseModel):
    """MCP 服务注册（stdio / http 两种标准传输）。"""
    id: str = ""
    name: str
    transport: str = "stdio"
    command: str = ""
    args: list[str] = []
    env: dict = {}
    url: str = ""
    enabled: bool = True


@app.post("/api/login")
async def login(req: LoginRequest):
    user = authenticate(req.username, req.password)
    if not user:
        log.warning("登录失败 username=%s（密码不记日志）", req.username)
        raise HTTPException(401, "invalid credentials")
    log.info("登录成功 username=%s -> userId=%s", req.username, user.id)
    return {"token": issue_token(user), "userId": user.id, "name": user.name}


@app.get("/api/me")
async def me(user: User = Depends(current_user)):
    return {"userId": user.id, "name": user.name, "authenticated": user.id != "anonymous"}


@app.get("/api/traces")
async def traces(limit: int = 50, user: User = Depends(current_user)):
    items = list_traces(limit)
    # 非管理员只看自己的 trace
    if user.id != "anonymous":
        items = [t for t in items if t.get("attributes", {}).get("user_id", user.id) == user.id]
    return {"traces": items}


@app.get("/api/traces/{trace_id}")
async def trace_detail(trace_id: str):
    t = get_trace(trace_id)
    if not t:
        raise HTTPException(404, "trace not found")
    return t


@app.get("/api/health")
async def health():
    return {"status": "ok", "providers": {n: provider_ready(p) for n, p in PROVIDERS.items()}}


@app.get("/api/cost")
async def cost(limit: int = 1000):
    """成本看板（估算）：总 spend、按模型拆分、调用次数。"""
    return cost_summary(limit)


@app.get("/api/agents")
async def agents():
    return {"agents": agent_catalog()}


# ---- 动态注册中心：自定义 Agent（A2A Agent Card 语义）----
@app.get("/api/agents/{aid}")
async def agent_detail_api(aid: str):
    d = registry.agent_detail(aid)
    if not d:
        raise HTTPException(404, "agent not found")
    return d


@app.post("/api/agents")
async def agent_create(req: AgentUpsertRequest):
    err = registry.validate_agent_payload(req.model_dump())
    if err:
        raise HTTPException(400, err)
    spec = registry.register_agent(req.model_dump())
    log.info("注册自定义 Agent id=%s name=%s tools=%s mcp_servers=%s", spec.id, spec.name, spec.tools, spec.mcp_servers)
    return {"ok": True, "agent": spec.__dict__}


@app.put("/api/agents/{aid}")
async def agent_update(aid: str, req: AgentUpsertRequest):
    err = registry.validate_agent_payload(req.model_dump(), exclude_id=aid)
    if err:
        raise HTTPException(400, err)
    spec = registry.update_agent(aid, req.model_dump())
    if not spec:
        raise HTTPException(404, "agent 不存在或为内置 Agent（内置不可编辑）")
    log.info("更新自定义 Agent id=%s name=%s", spec.id, spec.name)
    return {"ok": True, "agent": spec.__dict__}


@app.delete("/api/agents/{aid}")
async def agent_delete(aid: str):
    if not registry.unregister_agent(aid):
        raise HTTPException(404, "agent 不存在或为内置 Agent（内置不可删除）")
    log.info("删除自定义 Agent id=%s", aid)
    return {"ok": True}


# ---- MCP 服务注册（能力源管理，供 Agent 挂载）----
@app.get("/api/mcp-servers")
async def mcp_servers_list():
    return {"servers": registry.all_servers()}


@app.post("/api/mcp-servers")
async def mcp_server_create(req: MCPServerRequest):
    registry.all_servers()  # 确保缓存加载
    err = registry.validate_server_payload(req.model_dump())
    if err:
        raise HTTPException(400, err)
    s = registry.register_server(req.model_dump())
    log.info("注册 MCP 服务 id=%s name=%s transport=%s", s.id, s.name, s.transport)
    return {"ok": True, "server": s.safe_dict()}


@app.delete("/api/mcp-servers/{sid}")
async def mcp_server_delete(sid: str):
    if not registry.unregister_server(sid):
        raise HTTPException(404, "MCP 服务不存在或为内置服务（不可删除）")
    log.info("删除 MCP 服务 id=%s", sid)
    return {"ok": True}


@app.post("/api/mcp-servers/{sid}/test")
async def mcp_server_test(sid: str):
    """连通性测试：实际建立 MCP 会话并列出工具。"""
    s = registry.get_server(sid)
    if not s:
        raise HTTPException(404, "MCP 服务不存在")
    from mcp_client import MCPBridge
    bridge = MCPBridge(s.safe_dict())
    try:
        defs = await asyncio.wait_for(bridge.connect(), timeout=15)
        return {"ok": True, "tools": [{"name": d["function"]["name"], "description": d["function"]["description"]} for d in defs]}
    except Exception as e:
        log.warning("MCP 连通测试失败 id=%s: %s", sid, e)
        return JSONResponse(status_code=502, content={"error": str(e)[:300]})
    finally:
        try:
            await bridge.close()
        except Exception:
            pass


# ---- 内置工具清单（供新建 Agent 时勾选）----
@app.get("/api/tools")
async def builtin_tools():
    return {"tools": [{"name": t["name"], "description": t["description"]} for t in TOOL_DEFS.values()]}


@app.get("/.well-known/agent.json")
@app.get("/api/agent-cards")
async def agent_cards():
    """A2A Agent Card 能力发现文档。"""
    return card_document()


@app.get("/api/providers")
async def providers():
    return {
        name: {
            "models": p.models,
            "default": p.default_model,
            "ready": provider_ready(p),
        }
        for name, p in PROVIDERS.items()
    }


@app.get("/api/threads")
async def list_threads(user: User = Depends(current_user)):
    prefix = f"{user.id}::"
    return {
        "threads": [
            {"id": t.id.removeprefix(prefix), "createdAt": t.created_at, "messageCount": len(t.messages)}
            for key, t in sorted(_threads.items(), key=lambda x: -x[1].created_at)
            if key.startswith(prefix)
        ]
    }


@app.get("/api/threads/{thread_id}")
async def get_thread(thread_id: str, user: User = Depends(current_user)):
    key = scoped_thread_id(user.id, thread_id)
    t = _threads.get(key)
    if not t:
        raise HTTPException(404, "thread not found")
    return {"id": thread_id, "messages": t.messages}


@app.delete("/api/threads/{thread_id}")
async def delete_thread(thread_id: str, user: User = Depends(current_user)):
    _threads.pop(scoped_thread_id(user.id, thread_id), None)
    return {"ok": True}


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request, user: User = Depends(current_user)):
    """SSE 事件流：AG-UI 风格 + 可断点续传。

    - 首次请求：后台任务执行 Agent，事件写入 RunBuffer，边执行边回放。
    - 续传请求（带 runId + Last-Event-ID）：直接回放缓冲区中 seq 之后的事件，
      不重跑 Agent（避免重复调用模型/工具）。
    user_id 以 token 为准，防止越权。
    """
    user_id = user.id
    raw_thread = req.threadId or "thread-" + uuid.uuid4().hex[:12]
    thread_id = scoped_thread_id(user_id, raw_thread)
    thread = _threads.setdefault(thread_id, Thread(id=thread_id))
    log.info(
        "chat 收到请求 user=%s thread=%s provider=%s model=%s agentId=%s autoModel=%s image=%s msg_len=%d",
        user_id, raw_thread, req.provider, req.model, req.agentId,
        req.autoModel, "有" if req.image else "无", len(req.message),
    )
    log.debug("chat 消息内容 user=%s thread=%s text=%.200s", user_id, raw_thread, req.message)

    # 续传分支：runId 已存在 → 只回放，不重跑
    if req.runId and req.runId in _run_store:
        buf = _run_store.get(req.runId)
        if buf.owner != user_id:
            log.warning("续传越权拒绝 user=%s runId=%s owner=%s", user_id, req.runId, buf.owner)
            raise HTTPException(403, "run belongs to another user")
        last_seq = request.headers.get("last-event-id", "0")
        try:
            last_seq = int(last_seq)
        except ValueError:
            last_seq = 0

        async def replay():
            cursor = last_seq
            while True:
                async with buf.cond:
                    pending = buf.since(cursor)
                    if not pending and buf.done:
                        break
                    if not pending:
                        await buf.cond.wait()
                        continue
                for e in pending:
                    cursor = e.seq
                    yield e.frame
            yield SSEEncoder.done()

        return StreamingResponse(
            replay(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    # 新 run：建立缓冲区，后台执行 Agent
    run_id = req.runId or "run-" + uuid.uuid4().hex[:12]
    buf = _run_store.create(run_id, owner=user_id)
    history = list(thread.messages)
    log.info("chat 新建 run user=%s runId=%s history_len=%d", user_id, run_id, len(history))

    async def produce():
        """后台执行：Agent 事件写入缓冲区，执行完标记 done。"""
        assistant_text = ""
        _t0 = time.perf_counter()
        try:
            # 加载长期记忆（阻塞调用丢线程池）
            try:
                memories = await asyncio.to_thread(search_facts, user_id, req.message, 5)
                if memories:
                    log.info("记忆加载 user=%s runId=%s count=%d", user_id, run_id, len(memories))
            except Exception as e:
                log.warning("记忆加载失败（降级为空）user=%s: %s", user_id, e)
                memories = []

            async def memory_writer(uid, user_msg, assistant_msg):
                """业内标准写入管线（三层）：
                ① 廉价启发式闸门（瞬时，零成本）→ ② mem0 LLM 语义抽取
                （ADD/UPDATE/DELETE/NOOP，去重+过时覆盖）→ ③ 后台异步写入
                （不阻塞 RUN_FINISHED，写入延迟由用户无感知地承担）。"""
                from memory import is_worth_memorizing, add_conversation
                if not is_worth_memorizing(user_msg, assistant_msg):
                    return 0
                def _write():
                    try:
                        add_conversation(uid, user_msg, assistant_msg)
                        log.info("长期记忆写入 user=%s msg_len=%d", uid, len(user_msg))
                        return 1
                    except Exception as e:
                        log.warning("长期记忆写入失败（不影响回复）user=%s: %s", uid, e)
                        return 0
                asyncio.create_task(asyncio.to_thread(_write))
                return 1  # 已调度（异步执行）

            async for event in run_agent(
                user_message=req.message,
                history=history,
                thread_id=thread_id,
                provider=req.provider,
                model=req.model,
                user_id=user_id,
                memories=memories,
                on_memory_write=memory_writer,
                run_id=run_id,
                auto_model=req.autoModel,
                image=req.image,
                force_agent_id=req.agentId,
            ):
                async with buf.cond:
                    buf.append(SSEEncoder.encode(event))
                    buf.cond.notify_all()
                if event.type == "TEXT_MESSAGE_CONTENT":
                    assistant_text += event.raw_event.get("delta", "")
                if event.type == "RUN_FINISHED":
                    thread.messages.append({"role": "user", "content": req.message})
                    if assistant_text:
                        thread.messages.append({"role": "assistant", "content": assistant_text})
        except Exception as e:
            log.exception("chat 执行失败 runId=%s user=%s: %s", run_id, user_id, e)
            err = SSEEncoder.encode(run_error(thread_id, run_id, str(e)))
            async with buf.cond:
                buf.append(err)
                buf.cond.notify_all()
        finally:
            async with buf.cond:
                buf.mark_done()
                buf.cond.notify_all()
            log.info(
                "chat 执行结束 runId=%s user=%s 回复长度=%d 耗时=%.1fs",
                run_id, user_id, len(assistant_text), time.perf_counter() - _t0,
            )

    task = asyncio.create_task(produce())

    async def stream():
        cursor = 0
        try:
            while True:
                async with buf.cond:
                    pending = buf.since(cursor)
                    if not pending and buf.done:
                        break
                    if not pending:
                        await buf.cond.wait()
                        continue
                for e in pending:
                    cursor = e.seq
                    yield e.frame
            yield SSEEncoder.done()
        finally:
            # 客户端断开时不要取消后台 Agent：让它继续跑完并把结果留在缓冲里，
            # 这样用户凭 runId 重连就能续传。仅移除本地任务引用。
            pass

    # 持有任务引用，防止被 GC
    task.add_done_callback(lambda t: None)
    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
            "X-Run-Id": run_id,
        },
    )


@app.get("/api/memory")
async def get_memory_facts(user: User = Depends(current_user)):
    try:
        facts = await asyncio.to_thread(all_facts, user.id)
        return {"userId": user.id, "facts": facts}
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.post("/api/memory/add")
async def add_memory_fact(req: MemoryRequest, user: User = Depends(current_user)):
    try:
        await asyncio.to_thread(add_fact, user.id, req.text)
        return {"ok": True, "userId": user.id}
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.post("/api/memory/search")
async def search_memory(req: MemoryRequest, user: User = Depends(current_user)):
    try:
        facts = await asyncio.to_thread(search_facts, user.id, req.query, 5)
        return {"userId": user.id, "facts": facts}
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.post("/api/rag/ingest")
async def rag_ingest(req: RAGIngestRequest, user: User = Depends(current_user)):
    """把文档写入当前用户的私有知识库。"""
    try:
        result = await asyncio.to_thread(rag.ingest, user.id, req.text, req.title)
        return result
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.post("/api/rag/search")
async def rag_search_api(req: MemoryRequest, user: User = Depends(current_user)):
    """检索当前用户的私有知识库。"""
    try:
        hits = await asyncio.to_thread(rag.search, user.id, req.query, 5)
        return {"userId": user.id, "hits": hits}
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.get("/api/rag/stats")
async def rag_stats(user: User = Depends(current_user)):
    try:
        return await asyncio.to_thread(rag.stats, user.id)
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


# ---- 知识库管理（参考 Dify：文档卡片 + 片段 CRUD + 文件导入 + 远端知识源 + 检索试验场）----

class KBChunkRequest(BaseModel):
    title: str = "未命名文档"
    text: str


class KBSearchRequest(BaseModel):
    query: str
    top_k: int = 5
    include_remote: bool = True


class KBBindRequest(BaseModel):
    items: list[dict] = Field(default_factory=list)  # [{id, name}]


@app.post("/api/kb/upload")
async def kb_upload(file: UploadFile = File(...), title: str = "", user: User = Depends(current_user)):
    """上传文件入库：支持 .md / .txt / .pdf（可提取文本层的；扫描件需 OCR 不支持）。"""
    try:
        data = await file.read()
        if len(data) > 20 * 1024 * 1024:
            return JSONResponse(status_code=400, content={"error": "文件超过 20MB 限制"})
        result = await asyncio.to_thread(rag.ingest_file, user.id, file.filename, data, title)
        log.info("知识库文件入库 userId=%s file=%s chunks=%s", user.id, file.filename, result.get("chunks"))
        return result
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception as e:
        log.exception("知识库文件入库失败: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.get("/api/kb/documents")
async def kb_documents(user: User = Depends(current_user)):
    """文档卡片列表。"""
    try:
        docs = await asyncio.to_thread(rag.list_documents, user.id)
        return {"userId": user.id, "documents": docs, "stats": await asyncio.to_thread(rag.stats, user.id)}
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.get("/api/kb/chunks")
async def kb_chunks(title: str, user: User = Depends(current_user)):
    """某文档的片段列表。"""
    try:
        return {"title": title, "chunks": await asyncio.to_thread(rag.list_chunks, user.id, title)}
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.post("/api/kb/chunks")
async def kb_add_chunk(req: KBChunkRequest, user: User = Depends(current_user)):
    """手动新增知识片段（即时向量化入库）。"""
    try:
        result = await asyncio.to_thread(rag.add_chunk, user.id, req.title, req.text)
        return result
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.put("/api/kb/chunks/{point_id}")
async def kb_update_chunk(point_id: str, req: KBChunkRequest, user: User = Depends(current_user)):
    """编辑片段：重新向量化后原位替换。"""
    try:
        result = await asyncio.to_thread(rag.update_chunk, user.id, point_id, req.text)
        return result
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.delete("/api/kb/chunks/{point_id}")
async def kb_delete_chunk(point_id: str, user: User = Depends(current_user)):
    try:
        return await asyncio.to_thread(rag.delete_chunk, user.id, point_id)
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.delete("/api/kb/document")
async def kb_delete_document(title: str, user: User = Depends(current_user)):
    try:
        result = await asyncio.to_thread(rag.delete_document, user.id, title)
        log.info("知识库文档删除 userId=%s title=%s result=%s", user.id, title, result)
        return result
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.post("/api/kb/search")
async def kb_search(req: KBSearchRequest, user: User = Depends(current_user)):
    """检索试验场：本地私有库（+已绑定远端库）混合检索，带分数与来源标注。"""
    try:
        if req.include_remote:
            hits = await asyncio.to_thread(rag.search_hybrid, user.id, req.query, req.top_k)
        else:
            hits = await asyncio.to_thread(rag.search, user.id, req.query, req.top_k)
            for h in hits:
                h["source"] = "local"
        return {"query": req.query, "hits": hits}
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.get("/api/kb/remote")
async def kb_remote_list(user: User = Depends(current_user)):
    """智谱开放平台个人知识库列表（远端知识源候选）。"""
    try:
        kbs = await asyncio.to_thread(rag.remote_list)
        bound = {b["id"] for b in rag.bound_kb_ids(user.id)}
        return {"kbs": kbs, "boundIds": sorted(bound)}
    except Exception as e:
        log.exception("智谱远端知识库列表失败: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.post("/api/kb/remote/bind")
async def kb_remote_bind(req: KBBindRequest, user: User = Depends(current_user)):
    """绑定/解绑远端知识库（传空 items 即全部解绑）。绑定后 rag_search 会混合召回。"""
    try:
        items = await asyncio.to_thread(rag.set_bound_kbs, user.id, req.items)
        log.info("远端知识库绑定更新 userId=%s bound=%s", user.id, [i["name"] for i in items])
        return {"ok": True, "bound": items}
    except Exception as e:
        log.exception("接口处理失败（返回 502）: %s", e)
        return JSONResponse(status_code=502, content={"error": str(e)})


@app.get("/api/events")
async def events(user: User = Depends(current_user)):
    """主动消息推送通道（SSE）：定时任务到点执行后往这里推。"""
    q = scheduler.push_bus.subscribe(user.id)

    async def gen():
        try:
            yield SSEEncoder.comment("connected")
            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=15)
                    yield "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
                except asyncio.TimeoutError:
                    yield SSEEncoder.comment("ping")
        finally:
            scheduler.push_bus.unsubscribe(user.id, q)

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.get("/api/schedules")
async def list_schedules(user: User = Depends(current_user)):
    return {"schedules": scheduler.list_schedules(user.id)}


@app.post("/api/schedules")
async def add_schedule(req: ScheduleRequest, user: User = Depends(current_user)):
    s = scheduler.add(req.model_dump(), user.id)
    return {"ok": True, "schedule": s.__dict__}


@app.post("/api/schedules/{sched_id}/toggle")
async def toggle_schedule(sched_id: str, user: User = Depends(current_user)):
    s = scheduler.toggle(sched_id, user.id)
    if not s:
        raise HTTPException(404, "schedule not found")
    return {"ok": True, "schedule": s}


@app.delete("/api/schedules/{sched_id}")
async def delete_schedule(sched_id: str, user: User = Depends(current_user)):
    if not scheduler.remove(sched_id, user.id):
        raise HTTPException(404, "schedule not found")
    return {"ok": True}


# ---- 插件市场 ----
@app.get("/api/plugins")
async def plugin_catalog(user: User = Depends(current_user)):
    return {"plugins": plugins.catalog(user.id)}


@app.post("/api/plugins/{plugin_id}/toggle")
async def plugin_toggle(plugin_id: str, user: User = Depends(current_user)):
    result = plugins.toggle(user.id, plugin_id)
    if not result:
        raise HTTPException(404, "plugin not found")
    return {"ok": True, **result}


# ---- 可视化编排（工作流）----
@app.get("/api/workflows")
async def workflow_list(user: User = Depends(current_user)):
    return {"workflows": workflows.list_workflows(user.id)}


@app.post("/api/workflows")
async def workflow_create(req: WorkflowRequest, user: User = Depends(current_user)):
    wf = workflows.create(user.id, req.model_dump())
    ok, msg = workflows.validate(wf)
    return {"ok": ok, "message": msg, "workflow": wf}


@app.delete("/api/workflows/{wf_id}")
async def workflow_delete(wf_id: str, user: User = Depends(current_user)):
    if not workflows.delete(wf_id, user.id):
        raise HTTPException(404, "workflow not found")
    return {"ok": True}


@app.post("/api/workflows/{wf_id}/run")
async def workflow_run(wf_id: str, user: User = Depends(current_user)):
    """执行工作流：按拓扑序依次跑各节点 Agent，输出作为下一节点输入。"""
    wf = workflows.get(wf_id, user.id)
    if not wf:
        raise HTTPException(404, "workflow not found")
    ok, msg = workflows.validate(wf)
    if not ok:
        return JSONResponse(status_code=400, content={"error": msg})

    results = []
    carry = wf.get("input", "")
    for node in workflows.execution_order(wf):
        agent_id = node.get("agent_id")
        prompt = f"{node.get('label', agent_id)}：{carry}" if carry else (node.get("label") or carry)
        text = ""
        async for ev in run_agent(
            user_message=prompt or "请开始",
            history=[], user_id=user.id,
            force_agent_id=agent_id,
            thread_id=f"wf::{wf_id}",
        ):
            if ev.type == "TEXT_MESSAGE_CONTENT":
                text += ev.raw_event.get("delta", "")
        results.append({"node": node.get("id"), "agent_id": agent_id, "output": text[:800]})
        carry = text[:1500]
    return {"ok": True, "workflow_id": wf_id, "steps": results, "final": carry}


@app.post("/api/confirm")
async def confirm(req: ConfirmRequest):
    submit_confirmation(req.runId, req.toolCallId, req.approved)
    return {"ok": True}


@app.post("/api/test-model")
async def test_model(payload: dict):
    """快速连通性测试，返回模型一句话回复。"""
    provider = payload.get("provider", "deepseek")
    model = payload.get("model")
    if provider not in PROVIDERS:
        raise HTTPException(400, "unknown provider")
    try:
        msg = await chat_once(
            provider,
            [{"role": "user", "content": "用一句话说明你是谁，不超过20字。"}],
            model=model,
            timeout=30,
        )
        return {"provider": provider, "model": model or PROVIDERS[provider].default_model, "reply": msg.get("content", "")}
    except GatewayError as e:
        return JSONResponse(status_code=502, content={"error": str(e)})
