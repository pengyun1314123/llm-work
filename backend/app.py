"""全能 Agent 助理 — 后端服务入口。

启动：~/.local/bin/python3.11 -m uvicorn app:app --host 127.0.0.1 --port 8000
所有 API Key 从环境变量读取（DEEPSEEKAPIKEY / ZAPIKEY），不落盘。
"""
from __future__ import annotations

import os
import json
import time
import uuid
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import PROVIDERS, AGENTS, agent_catalog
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
from resume import RunStore, RunBuffer, BufferedEvent
from routing_policy import cost_summary
from store import store, STREAM_KEY, STREAM_GROUP
import tasks as taskmgr
import registry
import rag
import scheduler
import plugins
import workflows
import dataset
import asyncio
from tools import TOOL_DEFS
from debug import router as debug_router, init_debug
from redisadmin import router as redisadmin_router

# 用 FastAPI 的 Header 依赖解析 Bearer token
from fastapi import Header, Depends


def current_user(authorization: str | None = Header(default=None)) -> User:
    u = user_from_header(authorization)
    return u or User("anonymous", "anonymous", "")


def scoped_thread_id(user_id: str, thread_id: str) -> str:
    return f"{user_id}::{thread_id}"


# ---- 会话存储：内存缓存 + Redis 写穿（Redis 不可用自动降级纯内存）----
@dataclass
class Thread:
    id: str
    messages: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    title: str = ""  # 独立显示标题（由模型总结，只生成一次；id 保持不变）
    summary: str = ""  # 会话摘要 / 经历记忆（只生成一次；与事实画像记忆分离）


class ThreadRegistry:
    """会话注册表：读时缓存未命中 → 从 Store 加载（跨重启恢复）；写时写穿 Store。

    兼容原 dict 用法（setdefault/get/items/pop），对现有代码透明。
    """

    def __init__(self, st):
        self._cache: dict[str, Thread] = {}
        self.store = st

    def _from_stored(self, key: str, data: dict) -> Thread:
        t = Thread(id=key, messages=data.get("messages", []),
                   created_at=data.get("created_at", time.time()),
                   title=data.get("title", ""), summary=data.get("summary", ""))
        self._cache[key] = t
        return t

    def setdefault(self, key: str, default: Thread) -> Thread:
        if key in self._cache:
            return self._cache[key]
        uid, _, tid = key.partition("::")
        data = self.store.get_thread(uid, tid)
        if data:
            return self._from_stored(key, data)
        self._cache[key] = default
        return default

    def get(self, key: str, default=None):
        if key in self._cache:
            return self._cache[key]
        uid, _, tid = key.partition("::")
        data = self.store.get_thread(uid, tid)
        if data:
            return self._from_stored(key, data)
        return default

    def for_user(self, uid: str):
        """某用户的全部会话：内存缓存 + Store 惰性加载合并。"""
        seen = set()
        for key in list(self._cache.keys()):
            if key.startswith(uid + "::"):
                seen.add(key)
                yield key, self._cache[key]
        for rec in self.store.list_threads(uid):
            key = f"{uid}::{rec['id']}"
            if key not in seen:
                seen.add(key)
                yield key, self._from_stored(key, rec)

    def pop(self, key: str, default=None):
        uid, _, tid = key.partition("::")
        self.store.delete_thread(uid, tid)
        return self._cache.pop(key, default)

    def persist(self, key: str) -> None:
        """会话有更新后写穿 Redis（每轮 RUN_FINISHED 调一次，非每条消息）。"""
        t = self._cache.get(key)
        if not t:
            return
        uid, _, tid = key.partition("::")
        self.store.save_thread(uid, tid, t.messages, t.created_at, t.title, t.summary)


_threads = ThreadRegistry(store)


class ResilientRunStore(RunStore):
    """续传缓冲：内存优先（带实时 cond 等待），miss 时从 Redis 重建（跨重启回放）。"""

    def create(self, run_id: str, owner: str = "anonymous") -> RunBuffer:
        buf = super().create(run_id, owner)
        store.register_run(run_id, owner)
        return buf

    def get(self, run_id: str) -> RunBuffer | None:
        buf = super().get(run_id)
        if buf:
            return buf
        data = store.load_run(run_id)
        if not data:
            return None
        buf = RunBuffer(run_id=run_id, owner=data["owner"], done=data["done"])
        for i, body in enumerate(data["frames"], 1):
            buf.events.append(BufferedEvent(seq=i, frame=f"id: {i}\n{body}"))
        if data["done"]:
            buf.mark_done()
        self._runs[run_id] = buf
        log.info("run 缓冲从 Redis 重建（跨重启续传）runId=%s frames=%d", run_id, len(data["frames"]))
        return buf


_run_store = ResilientRunStore()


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
    # 存储层：Redis 优先，不可用降级内存
    log.info("存储后端：%s%s", store.backend,
             f"（Redis 不可用，降级内存：{store.error}）" if store.backend == "memory" else "")
    # MQ 桥接：Redis（Streams 消费组优先 / 服务端 <5.0 降级 Pub/Sub）→ 进程内 PushBus
    # 后台线程收消息，call_soon_threadsafe 投递到事件循环里的 PushBus（/api/events 消费）
    if store.backend == "redis":
        _loop = asyncio.get_running_loop()

        def _deliver(uid: str, payload: dict) -> None:
            scheduler.mq_bridge_state["messages"] += 1
            _loop.call_soon_threadsafe(scheduler.push_bus.publish, uid, payload)

        if store.mq_mode == "stream":
            def _mq_bridge_stream():
                consumer = f"bridge-{os.getpid()}"
                if not store.stream_bridge_init(consumer):
                    return
                scheduler.mq_bridge_state.update(running=True, started=time.time(), mode="stream")
                try:
                    while True:
                        try:
                            msgs = store.stream_bridge_consume(consumer)
                        except Exception:
                            time.sleep(1)  # Redis 抖动/重启：退避后继续（消息在流里不丢）
                            continue
                        for eid, uid, payload in msgs:
                            _deliver(uid, payload)
                            store.stream_ack([eid])  # 投递成功才 ack（at-least-once）
                finally:
                    scheduler.mq_bridge_state["running"] = False

            threading.Thread(target=_mq_bridge_stream, daemon=True, name="mq-bridge-stream").start()
            log.info("MQ 桥接已启动（Redis Streams 消费组 %s @ %s，持久化 at-least-once）",
                     STREAM_GROUP, STREAM_KEY)
        else:
            def _mq_bridge():
                ps = store.subscribe_bridge()
                if not ps:
                    return
                scheduler.mq_bridge_state.update(running=True, started=time.time(), mode="pubsub")
                try:
                    for msg in ps.listen():
                        if msg.get("type") != "pmessage":
                            continue
                        try:
                            uid = str(msg.get("channel", "")).rsplit(":", 1)[-1]
                            payload = json.loads(msg.get("data", "{}"))
                            _deliver(uid, payload)
                        except Exception:
                            continue
                finally:
                    scheduler.mq_bridge_state["running"] = False

            threading.Thread(target=_mq_bridge, daemon=True, name="mq-bridge").start()
            log.info("MQ 桥接已启动（Redis Pub/Sub llmwork:notify:*；服务端 %s < 5.0 不支持 Streams，已降级）",
                     store.redis_version or "未知版本")
    # 可恢复任务：处理跨重启遗留（AUTO_RESUME_TASKS=1 全局自动继续，否则按用户设置）
    _auto_resume = os.environ.get("AUTO_RESUME_TASKS", "0") in ("1", "true")
    try:
        rec_stats = taskmgr.recover_tasks(_auto_resume)
        if rec_stats.get("resumed") or rec_stats.get("interrupted"):
            log.info("任务恢复：%s", rec_stats)
    except Exception as e:
        log.warning("任务恢复失败（不影响服务启动）：%s", e)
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
    # 分层记忆回填：把旧版已生成但仅存在会话里的 summary 一次性补成 L1 episode
    try:
        from episodic import add_episode, list_episodes
        import auth
        backfilled = 0
        for uid in auth._USERS:
            existing = {e.get("threadId") for e in list_episodes(uid)}
            for key, t in list(_threads.for_user(uid)):
                _, _, tid = key.partition("::")
                if t.summary and tid not in existing:
                    add_episode(uid, thread_id=tid, title=getattr(t, "title", ""),
                                summary=t.summary, created_at=t.created_at)
                    backfilled += 1
        if backfilled:
            log.info("分层记忆回填：%d 条旧会话摘要补入 L1", backfilled)
    except Exception as e:
        log.warning("分层记忆回填失败（不影响服务启动）：%s", e)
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
app.include_router(redisadmin_router)
from curate import router as curate_router
from curate import set_optout as curate_set_optout, _load_optout as curate_set_optout_load
app.include_router(curate_router)  # 后训练数据治理（M2，仅 admin）

from training import router as training_router
app.include_router(training_router)  # 训练闭环：阿里云百炼托管微调对接（M3，仅 admin）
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
    return {
        "status": "ok",
        "providers": {n: provider_ready(p) for n, p in PROVIDERS.items()},
        "store": store.backend,  # redis | memory（Redis 不可用自动降级）
        "mqMode": store.mq_mode,  # stream（>=5.0）| pubsub（<5.0 降级）| bus（无 Redis）
        "redisVersion": store.redis_version,
        "autoResume": os.environ.get("AUTO_RESUME_TASKS", "0") in ("1", "true"),
    }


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


_title_inflight: set[str] = set()  # 防止 5 轮自动触发与切换触发并发重复生成


async def ensure_thread_title(uid: str, tid: str) -> str:
    """为会话生成一次显示标题（幂等：已有标题或正在生成时直接返回，只改一次）。"""
    from title import generate_title
    key = scoped_thread_id(uid, tid)
    t = _threads.get(key)
    if not t:
        return ""
    if t.title:
        return t.title
    if key in _title_inflight:
        return ""
    _title_inflight.add(key)
    try:
        title = await generate_title(t.messages)
        if title:
            t.title = title
            _threads.persist(key)
            store.notify(uid, {"type": "thread_titled", "threadId": tid, "title": title})
        return title
    finally:
        _title_inflight.discard(key)


_summary_inflight: set[str] = set()  # 防止 5 轮自动触发与切换触发并发重复生成


async def ensure_thread_summary(uid: str, tid: str) -> str:
    """为会话生成一次摘要（幂等：已有摘要或正在生成时直接返回，只改一次）。"""
    from summary import generate_summary
    key = scoped_thread_id(uid, tid)
    t = _threads.get(key)
    if not t:
        return ""
    if t.summary:
        return t.summary
    if key in _summary_inflight:
        return ""
    _summary_inflight.add(key)
    try:
        summary = await generate_summary(t.messages)
        if summary:
            t.summary = summary
            _threads.persist(key)
            # 分层记忆：同步写一条 L1 episode（独立 180 天存储，不随会话 7 天 TTL 消失）
            from episodic import add_episode
            add_episode(uid, thread_id=tid, title=t.title, summary=summary,
                        created_at=t.created_at)
            store.notify(uid, {"type": "thread_summarized", "threadId": tid, "summary": summary})
        return summary
    finally:
        _summary_inflight.discard(key)


def _episodic_summaries(uid: str, message: str, exclude_tid: str = "") -> list[dict]:
    """分层记忆混合召回：向量 + 关键词 RRF + 时效衰减，替代原 bigram 筛选。"""
    from episodic import retrieve
    return retrieve(uid, message, exclude_thread=exclude_tid)


@app.get("/api/threads")
async def list_threads(user: User = Depends(current_user)):
    prefix = f"{user.id}::"
    return {
        "threads": [
            {"id": t.id.removeprefix(prefix), "createdAt": t.created_at,
             "messageCount": len(t.messages), "title": t.title, "summary": t.summary}
            for key, t in sorted(_threads.for_user(user.id), key=lambda x: -x[1].created_at)
            if key.startswith(prefix)
        ]
    }


@app.get("/api/threads/{thread_id}")
async def get_thread(thread_id: str, user: User = Depends(current_user)):
    key = scoped_thread_id(user.id, thread_id)
    t = _threads.get(key)
    if not t:
        raise HTTPException(404, "thread not found")
    return {"id": thread_id, "title": t.title, "summary": t.summary, "messages": t.messages}


@app.post("/api/threads/{thread_id}/title")
async def make_thread_title(thread_id: str, user: User = Depends(current_user)):
    """切换新对话时触发：为旧会话生成一次标题与摘要（只改一次，幂等）。"""
    key = scoped_thread_id(user.id, thread_id)
    if not _threads.get(key):
        raise HTTPException(404, "thread not found")
    title = await ensure_thread_title(user.id, thread_id)
    await ensure_thread_summary(user.id, thread_id)
    return {"id": thread_id, "title": title}


@app.post("/api/threads/{thread_id}/summary")
async def make_thread_summary(thread_id: str, user: User = Depends(current_user)):
    """手动/切换时触发：为会话生成一次摘要（只改一次，幂等）。"""
    key = scoped_thread_id(user.id, thread_id)
    if not _threads.get(key):
        raise HTTPException(404, "thread not found")
    summary = await ensure_thread_summary(user.id, thread_id)
    return {"id": thread_id, "summary": summary}


@app.delete("/api/threads/{thread_id}")
async def delete_thread(thread_id: str, user: User = Depends(current_user)):
    _threads.pop(scoped_thread_id(user.id, thread_id), None)
    return {"ok": True}


# ---- 分层记忆（L0/L1/L2/L3）管理接口 ----

@app.get("/api/episodes")
async def list_episodes(user: User = Depends(current_user)):
    """当前用户的分层记忆：L1 会话摘要 + L2 主题聚合 + 检索策略统计。"""
    import episodic
    return {
        "userId": user.id,
        "stats": episodic.stats(user.id),
        "items": episodic.list_episodes(user.id),
    }


@app.post("/api/episodes/consolidate")
async def consolidate_episodes(user: User = Depends(current_user)):
    """触发 L1→L2 主题聚合（幂等，零额外模型调用）。"""
    import episodic
    return {"userId": user.id, "result": episodic.consolidate(user.id)}


@app.delete("/api/episodes/{episode_id}")
async def delete_episode(episode_id: str, user: User = Depends(current_user)):
    """删除指定分层记忆条目（严格按 userId 归属校验）。"""
    import episodic
    ok = episodic.delete_episode(user.id, episode_id)
    if not ok:
        raise HTTPException(404, "episode not found")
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

    # 任务登记（可恢复任务：进程重启遗留的 running 由启动恢复/用户按钮处理）
    taskmgr.start_task(run_id, user_id, "chat", raw_thread, req.model_dump(), label=req.message[:40])

    async def produce():
        await execute_chat_run(
            user_id=user_id,
            raw_thread=raw_thread,
            thread_id=thread_id,
            run_id=run_id,
            buf=buf,
            message=req.message,
            history=history,
            provider=req.provider,
            model=req.model,
            agent_id=req.agentId,
            auto_model=req.autoModel,
            image=req.image,
            notify_user=False,  # 交互式同步流：用户在线看着，不需要 MQ 完成通知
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


# 持有后台任务强引用（asyncio 对 task 只持弱引用，官方建议显式持有防 GC 中断）
_bg_tasks: set = set()


def _spawn_bg(coro):
    """创建后台任务并持有引用，结束时自动移除。"""
    t = asyncio.create_task(coro)
    _bg_tasks.add(t)
    t.add_done_callback(_bg_tasks.discard)
    return t


async def execute_chat_run(
    *, user_id: str, raw_thread: str, thread_id: str, run_id: str, buf: RunBuffer,
    message: str, history: list, provider: str | None, model: str | None,
    agent_id: str | None, auto_model: bool, image: str | None,
    notify_user: bool,
):
    """chat Agent 执行体（chat 端点与任务恢复共用）。

    - buf 由调用方创建并传入：端点路径 stream() 与执行体共享同一缓冲；
      恢复路径由执行器新建缓冲（Redis 帧同步重置）。
    - 事件写内存缓冲（实时 SSE）+ Redis 写穿（跨重启续传回放）；
    - RUN_FINISHED 后落会话消息（Redis 写穿）与任务终态；
    - notify_user=True（后台任务/自动恢复执行）→ 完成或失败都发 MQ 事件给前端。
    """
    thread = _threads.setdefault(thread_id, Thread(id=thread_id))
    assistant_text = ""
    _t0 = time.perf_counter()
    error = ""
    try:
        # 加载长期记忆（阻塞调用丢线程池）
        try:
            memories = await asyncio.to_thread(search_facts, user_id, message, 5)
            if memories:
                log.info("记忆加载 user=%s runId=%s count=%d", user_id, run_id, len(memories))
        except Exception as e:
            log.warning("记忆加载失败（降级为空）user=%s: %s", user_id, e)
            memories = []

        # 待澄清冲突：注入下一轮 system prompt，让助理主动反问，不污染记忆条目
        try:
            from memory import pending_clarification
            clarification = pending_clarification(user_id)
        except Exception:
            clarification = None

        async def memory_writer(uid, user_msg, assistant_msg):
            """写入治理管线（三层）：
            ① 廉价规则闸门（寒暄/短句/代码/假设玩笑，零成本）→ ② 一次 LLM 准入与冲突裁决
            （事实性/置信度 + 矛盾检测；conflict 且非明确纠正 → 登记待澄清、不落库）→
            ③ 后台异步写入 mem0（旧事实标 superseded 留审计，新事实打置信度标记）。"""
            from memory import (
                is_worth_memorizing, add_conversation, judge_candidate,
                snapshot_ids, stamp_new_facts, mark_superseded,
                set_pending, clear_pending, get_pending, all_facts_detail,
            )
            if not is_worth_memorizing(user_msg, assistant_msg):
                if get_pending(uid):
                    clear_pending(uid)  # 用户否认/换话题 → 撤销待澄清，避免反复追问
                return 0
            verdict = await judge_candidate(uid, user_msg)
            if not verdict["eligible"]:
                if verdict["reason"] != "裁决不可用":
                    clear_pending(uid)
                log.info("记忆准入拒绝 user=%s reason=%s", uid, verdict["reason"])
                return 0
            if verdict["conflict"] and not verdict["correction"]:
                existing = {x["id"]: x["memory"] for x in all_facts_detail(uid)}
                old = "；".join(existing.get(i, "")[:80] for i in verdict["conflict_ids"] if existing.get(i))
                set_pending(uid, {"old_fact": old, "new_fact": user_msg[:120], "reason": verdict["reason"]})
                log.info("记忆冲突待澄清 user=%s conflict_ids=%s", uid, verdict["conflict_ids"])
                return 0
            def _write():
                try:
                    before = snapshot_ids(uid)
                    if verdict["conflict"] and verdict["correction"]:
                        mark_superseded(uid, verdict["conflict_ids"])
                    add_conversation(uid, user_msg, assistant_msg)
                    n = stamp_new_facts(uid, before, verdict["confidence"], verdict["category"])
                    clear_pending(uid)
                    log.info("长期记忆写入 user=%s msg_len=%d confidence=%s stamped=%d",
                             uid, len(user_msg), verdict["confidence"], n)
                    return 1
                except Exception as e:
                    log.warning("长期记忆写入失败（不影响回复）user=%s: %s", uid, e)
                    return 0
            asyncio.create_task(asyncio.to_thread(_write))
            return 1  # 已调度（异步执行）

        # 跨会话经历摘要：只挑与当前消息相关的过往对话摘要注入，不污染事实画像
        try:
            episodic = _episodic_summaries(user_id, message, exclude_tid=thread_id)
        except Exception as e:
            log.warning("历史摘要筛选失败（降级为空）user=%s: %s", user_id, e)
            episodic = []

        async for event in run_agent(
            user_message=message,
            history=history,
            thread_id=thread_id,
            provider=provider,
            model=model,
            user_id=user_id,
            memories=memories,
            clarification=clarification,
            episodic_summaries=episodic,
            on_memory_write=memory_writer,
            run_id=run_id,
            auto_model=auto_model,
            image=image,
            force_agent_id=agent_id,
        ):
            body = SSEEncoder.encode(event)
            async with buf.cond:
                buf.append(body)
                buf.cond.notify_all()
            await asyncio.to_thread(store.append_frame, run_id, body)  # Redis 写穿
            if event.type == "TEXT_MESSAGE_CONTENT":
                assistant_text += event.raw_event.get("delta", "")
            if event.type == "RUN_FINISHED":
                thread.messages.append({"role": "user", "content": message})
                if assistant_text:
                    thread.messages.append({"role": "assistant", "content": assistant_text})
                _threads.persist(thread_id)  # 会话写穿 Redis（跨重启保留）
                # 聊满 5 轮且尚无标题/摘要 → 后台各生成一次（不阻塞 SSE，只改一次）
                from title import TITLE_ROUNDS
                from summary import SUMMARY_ROUNDS
                user_rounds = sum(1 for m in thread.messages if m.get("role") == "user")
                if user_rounds >= TITLE_ROUNDS:
                    if not thread.title:
                        asyncio.create_task(ensure_thread_title(user_id, thread_id))
                    if not thread.summary:
                        asyncio.create_task(ensure_thread_summary(user_id, thread_id))
    except Exception as e:
        error = str(e)
        log.exception("chat 执行失败 runId=%s user=%s: %s", run_id, user_id, e)
        err = SSEEncoder.encode(run_error(thread_id, run_id, error))
        async with buf.cond:
            buf.append(err)
            buf.cond.notify_all()
        await asyncio.to_thread(store.append_frame, run_id, err)
    finally:
        async with buf.cond:
            buf.mark_done()
            buf.cond.notify_all()
        await asyncio.to_thread(store.mark_run_done, run_id, error)
        # 任务终态 + MQ 通知（仅后台/恢复执行时通知，交互流不推）
        if error:
            taskmgr.finish_task(run_id, "failed", error)
            if notify_user:
                taskmgr.notify(user_id, {"type": "task_failed", "kind": "chat", "runId": run_id,
                                         "threadId": raw_thread, "message": f"任务执行失败：{error[:120]}"})
        else:
            taskmgr.finish_task(run_id, "done")
            if notify_user:
                taskmgr.notify(user_id, {"type": "task_finished", "kind": "chat", "runId": run_id,
                                         "threadId": raw_thread, "message": "上次未完成任务已继续完成"})
        log.info(
            "chat 执行结束 runId=%s user=%s 回复长度=%d 耗时=%.1fs error=%s",
            run_id, user_id, len(assistant_text), time.perf_counter() - _t0, error[:80],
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
async def events(request: Request, user: User = Depends(current_user)):
    """主动消息推送通道（SSE）：定时任务推送 + 后台任务完成/失败的 MQ 事件。

    支持 ?token= 查询参数鉴权（浏览器 EventSource 无法自定义 Header）。
    """
    if user.id == "anonymous":
        from auth import verify_token
        u = verify_token(request.query_params.get("token", ""))
        if not u:
            raise HTTPException(401, "事件通道需要登录后使用")
        user = u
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


# ---- 可恢复任务（断点任务管理）与用户设置 ----

async def _chat_executor(rec: dict):
    """chat 任务的恢复执行器：按登记的原始请求重跑（后台执行 + MQ 通知）。"""
    p = rec.get("payload", {})
    uid = rec["userId"]
    await execute_chat_run(
        user_id=uid,
        raw_thread=rec.get("threadId", "resumed"),
        thread_id=f"{uid}::{rec.get('threadId', 'resumed')}",
        run_id=rec["runId"],
        buf=_run_store.create(rec["runId"], owner=uid),  # 新缓冲，Redis 帧同步重置
        message=p.get("message", ""),
        history=[],  # 恢复重跑不带历史（原会话消息已在执行完成时落库；此轮独立）
        provider=p.get("provider"),
        model=p.get("model"),
        agent_id=p.get("agentId"),
        auto_model=bool(p.get("autoModel")),
        image=p.get("image"),
        notify_user=True,
    )


taskmgr.register_executor("chat", _chat_executor)


@app.get("/api/tasks")
async def list_tasks(status: str | None = None, user: User = Depends(current_user)):
    if user.id == "anonymous":
        raise HTTPException(401, "任务列表需要登录后使用")
    return {
        "backend": store.backend,
        "tasks": [
            {k: t.get(k) for k in ("runId", "type", "threadId", "label", "status", "error",
                                   "createdAt", "finishedAt", "progress", "result")}
            for t in taskmgr.list_tasks(user.id, status)
        ],
    }


@app.post("/api/tasks/{run_id}/resume")
async def resume_task(run_id: str, user: User = Depends(current_user)):
    """用户手动继续一个中断/失败的任务（后台重新执行，完成经 MQ 通知）。"""
    r = taskmgr.resume_task(run_id, user.id)
    if not r.get("ok"):
        raise HTTPException(400, r.get("error", "cannot resume"))
    return r


@app.post("/api/tasks/{run_id}/cancel")
async def cancel_task(run_id: str, user: User = Depends(current_user)):
    """放弃一个中断/失败的任务。"""
    r = taskmgr.cancel_task(run_id, user.id)
    if not r.get("ok"):
        raise HTTPException(400, r.get("error", "cannot cancel"))
    return r


class SettingsRequest(BaseModel):
    resumeUnfinished: bool = False
    compareGroup: bool | None = None  # 双答案对比采集组开关（None = 不修改）
    trainingOptOut: bool | None = None  # 退出训练数据采集（None = 不修改）


@app.get("/api/settings")
async def get_settings(user: User = Depends(current_user)):
    if user.id == "anonymous":
        raise HTTPException(401, "设置需要登录后使用")
    return {
        "backend": store.backend,
        "resumeUnfinished": bool(store.get_setting(user.id, "resumeUnfinished", False)),
        "compareGroup": bool(store.get_setting(user.id, "compareGroup", False)),
        "trainingOptOut": user.id in curate_set_optout_load(),
        "serverAutoResume": os.environ.get("AUTO_RESUME_TASKS", "0") in ("1", "true"),
    }


@app.put("/api/settings")
async def put_settings(req: SettingsRequest, user: User = Depends(current_user)):
    """页面选项（存 Redis，跨重启生效）：重启自动继续任务 / 对比采集组 / 退出训练数据采集。"""
    if user.id == "anonymous":
        raise HTTPException(401, "设置需要登录后使用")
    store.set_setting(user.id, "resumeUnfinished", req.resumeUnfinished)
    if req.compareGroup is not None:
        store.set_setting(user.id, "compareGroup", req.compareGroup)
    if req.trainingOptOut is not None:
        curate_set_optout(user.id, req.trainingOptOut)
    return {
        "ok": True, "resumeUnfinished": req.resumeUnfinished,
        "compareGroup": bool(store.get_setting(user.id, "compareGroup", False)),
        "trainingOptOut": user.id in curate_set_optout_load(),
        "backend": store.backend,
    }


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


async def _run_workflow_bg(rec: dict):
    """工作流后台执行体（异步任务）：逐节点跑 Agent，完成/失败发 MQ 事件。"""
    wf_id = rec["payload"]["workflow_id"]
    uid = rec["userId"]
    run_id = rec["runId"]
    try:
        wf = workflows.get(wf_id, uid)
        results = []
        carry = wf.get("input", "")
        order = workflows.execution_order(wf)
        for i, node in enumerate(order):
            agent_id = node.get("agent_id")
            prompt = f"{node.get('label', agent_id)}：{carry}" if carry else (node.get("label") or carry)
            text = ""
            async for ev in run_agent(
                user_message=prompt or "请开始",
                history=[], user_id=uid,
                force_agent_id=agent_id,
                thread_id=f"wf::{wf_id}",
            ):
                if ev.type == "TEXT_MESSAGE_CONTENT":
                    text += ev.raw_event.get("delta", "")
            results.append({"node": node.get("id"), "agent_id": agent_id, "output": text[:800]})
            carry = text[:1500]
            store.update_task(run_id, progress=f"{i + 1}/{len(order)}")
        taskmgr.finish_task(run_id, "done")
        store.update_task(run_id, result=carry[:2000])
        taskmgr.notify(uid, {
            "type": "task_finished", "kind": "workflow", "runId": run_id,
            "workflowId": wf_id, "message": f"工作流「{rec.get('label', wf_id)}」执行完成",
            "final": carry[:600], "steps": len(results),
        })
        log.info("工作流后台执行完成 runId=%s wf=%s 节点=%d", run_id, wf_id, len(results))
    except Exception as e:
        log.exception("工作流后台执行失败 runId=%s wf=%s: %s", run_id, wf_id, e)
        taskmgr.finish_task(run_id, "failed", str(e))
        taskmgr.notify(uid, {
            "type": "task_failed", "kind": "workflow", "runId": run_id,
            "workflowId": wf_id, "message": f"工作流「{rec.get('label', wf_id)}」执行失败：{str(e)[:120]}",
        })


@app.post("/api/workflows/{wf_id}/run")
async def workflow_run(wf_id: str, user: User = Depends(current_user)):
    """执行工作流：提交为异步后台任务（长/复杂任务，业内标准），
    立即返回 taskId，完成后经 MQ（Redis Pub/Sub → /api/events）推送结果。"""
    wf = workflows.get(wf_id, user.id)
    if not wf:
        raise HTTPException(404, "workflow not found")
    ok, msg = workflows.validate(wf)
    if not ok:
        return JSONResponse(status_code=400, content={"error": msg})

    run_id = "wf-" + uuid.uuid4().hex[:12]
    rec = taskmgr.start_task(run_id, user.id, "workflow", f"wf::{wf_id}",
                             {"workflow_id": wf_id}, label=f"工作流 {wf.get('name', wf_id)}")
    _spawn_bg(_run_workflow_bg(rec))
    return {
        "ok": True, "async": True, "taskId": run_id, "status": "running",
        "message": "工作流已提交后台执行，完成后经通知通道推送结果",
    }


@app.post("/api/confirm")
async def confirm(req: ConfirmRequest):
    submit_confirmation(req.runId, req.toolCallId, req.approved)
    return {"ok": True}


# ================= 后训练数据采集（M1，方案见 docs/后训练数据与模型自进化方案.md）=================

class FeedbackRequest(BaseModel):
    runId: str
    rating: str  # "up" | "down"
    threadId: str = ""
    comment: str = ""


@app.post("/api/feedback")
async def feedback(req: FeedbackRequest, user: User = Depends(current_user)):
    """前端 👍/👎 反馈：落盘并自动内嵌该 run 的完整 messages（供 M2 构造偏好对）。"""
    ok = dataset.record_feedback(
        run_id=req.runId, user_id=user.id, thread_id=req.threadId,
        rating=req.rating, comment=req.comment,
    )
    if not ok:
        raise HTTPException(400, "反馈落盘失败（rating 非法或写入异常）")
    return {"ok": True}


class CompareRequest(BaseModel):
    message: str
    threadId: str = ""


class CompareChooseRequest(BaseModel):
    runId: str
    candidateId: str  # "A" | "B"
    threadId: str = ""


# 对比采集运行中的 pending 状态（进程内；跨重启未点选的对比自然作废，符合"只记主动点选"）
_compare_runs: dict[str, dict] = {}

# 对比采集候选池：优先跨厂商组合（deepseek + zhipu，区分度大）；某厂商 key 缺失时取可用者
_COMPARE_MODEL_POOL = [
    ("deepseek", "deepseek-chat"),
    ("zhipu", "glm-4-flash"),
    ("zhipu", "glm-4-plus"),
]


def _pick_compare_pair() -> list[tuple[str, str]]:
    ready = [(p, m) for p, m in _COMPARE_MODEL_POOL if provider_ready(PROVIDERS[p])]
    if len(ready) < 2:
        return ready
    cross = [t for t in ready if t[0] == "deepseek"][:1] + [t for t in ready if t[0] == "zhipu"][:1]
    return cross if len(cross) == 2 else ready[:2]


@app.post("/api/compare")
async def compare(req: CompareRequest, user: User = Depends(current_user)):
    """双答案对比采集：一次生成两个候选答案（不同模型），等用户主动点选。

    纯文本对比（不带工具/沙箱/RAG），保持两候选条件一致；单轮对话（含少量历史上下文）。
    """
    pair = _pick_compare_pair()
    if len(pair) < 2:
        raise HTTPException(400, "对比采集需要两个可用模型（请配置 DEEPSEEKAPIKEY 与 ZAPIKEY）")

    thread_id = scoped_thread_id(user.id, req.threadId or "default")
    thread = _threads.setdefault(thread_id, Thread(id=thread_id))
    history = list(thread.messages)[-6:]
    messages = [{"role": "system", "content": AGENTS["general"].system_prompt}]
    for h in history:
        messages.append({"role": h["role"], "content": str(h.get("content", ""))})
    messages.append({"role": "user", "content": req.message})

    async def _gen(p, m):
        try:
            msg = await chat_once(p, messages, m, timeout=60.0)
            return {"text": str(msg.get("content", "") or ""), "error": ""}
        except GatewayError as e:
            return {"text": "", "error": str(e)[:200]}

    results = await asyncio.gather(_gen(pair[0][0], pair[0][1]), _gen(pair[1][0], pair[1][1]))
    candidates = [
        {"id": cid, "provider": p, "model": m, "text": r["text"], "error": r["error"]}
        for cid, (p, m), r in zip(("A", "B"), pair, results)
    ]
    if all(c["error"] for c in candidates):
        raise HTTPException(502, f"两个模型均调用失败：{candidates[0]['error']} / {candidates[1]['error']}")

    run_id = "cmp-" + uuid.uuid4().hex[:12]
    _compare_runs[run_id] = {
        "user_id": user.id, "thread_id": thread_id, "raw_thread": req.threadId or "default",
        "message": req.message, "candidates": candidates, "ts": time.time(),
    }
    dataset.record_compare_run(
        run_id=run_id, user_id=user.id, thread_id=thread_id,
        message=req.message, history=history,
        candidates=[{k: c[k] for k in ("id", "provider", "model", "error")} for c in candidates],
    )
    log.info("对比采集生成完成 runId=%s user=%s models=%s", run_id, user.id, [c["model"] for c in candidates])
    return {"runId": run_id, "threadId": req.threadId, "candidates": candidates}


@app.post("/api/compare/choose")
async def compare_choose(req: CompareChooseRequest, user: User = Depends(current_user)):
    """用户主动点选：chosen/rejected 偏好对落盘，chosen 写入会话历史。"""
    run = _compare_runs.get(req.runId)
    if not run:
        raise HTTPException(404, "对比不存在或已过期（只记主动点选，未点选的对比不产生数据）")
    if run["user_id"] != user.id:
        raise HTTPException(403, "对比属于其他用户")
    chosen = next((c for c in run["candidates"] if c["id"] == req.candidateId), None)
    if not chosen or chosen["error"]:
        raise HTTPException(400, "候选不存在或生成失败，不可选")
    rejected = next(c for c in run["candidates"] if c["id"] != req.candidateId)

    dataset.record_pair_choice(
        run_id=req.runId, user_id=user.id, thread_id=run["thread_id"], message=run["message"],
        chosen={"id": chosen["id"], "provider": chosen["provider"], "model": chosen["model"], "text": chosen["text"]},
        rejected={"id": rejected["id"], "provider": rejected["provider"], "model": rejected["model"], "text": rejected["text"]},
    )

    # chosen 进入会话历史（前端本地已渲染双候选卡片，点选后自行收尾）
    thread = _threads.setdefault(run["thread_id"], Thread(id=run["thread_id"]))
    thread.messages.append({"role": "user", "content": run["message"]})
    thread.messages.append({"role": "assistant", "content": chosen["text"]})
    _threads.persist(run["thread_id"])
    _compare_runs.pop(req.runId, None)
    return {"ok": True, "chosen": chosen["id"], "chosenModel": chosen["model"]}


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
