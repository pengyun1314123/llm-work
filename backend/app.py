"""全能 Agent 助理 — 后端服务入口。

启动：~/.local/bin/python3.11 -m uvicorn app:app --host 127.0.0.1 --port 8000
所有 API Key 从环境变量读取（DEEPSEEKAPIKEY / ZAPIKEY），不落盘。
"""
from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import PROVIDERS, agent_catalog
from events import SSEEncoder
from gateway import GatewayError, chat_once, provider_ready
from orchestrator import run_agent, submit_confirmation


# ---- 内存会话存储（演示用；生产可换 Redis）----
@dataclass
class Thread:
    id: str
    messages: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


_threads: dict[str, Thread] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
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
    yield


app = FastAPI(title="llm-work Agent Assistant", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    threadId: str | None = None
    provider: str | None = None
    model: str | None = None


class ConfirmRequest(BaseModel):
    runId: str
    toolCallId: str
    approved: bool


@app.get("/api/health")
async def health():
    return {"status": "ok", "providers": {n: provider_ready(p) for n, p in PROVIDERS.items()}}


@app.get("/api/agents")
async def agents():
    return {"agents": agent_catalog()}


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
async def list_threads():
    return {
        "threads": [
            {"id": t.id, "createdAt": t.created_at, "messageCount": len(t.messages)}
            for t in sorted(_threads.values(), key=lambda x: -x.created_at)
        ]
    }


@app.get("/api/threads/{thread_id}")
async def get_thread(thread_id: str):
    t = _threads.get(thread_id)
    if not t:
        raise HTTPException(404, "thread not found")
    return {"id": t.id, "messages": t.messages}


@app.delete("/api/threads/{thread_id}")
async def delete_thread(thread_id: str):
    _threads.pop(thread_id, None)
    return {"ok": True}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """SSE 事件流：AG-UI 风格。"""
    thread_id = req.threadId or "thread-" + uuid.uuid4().hex[:12]
    thread = _threads.setdefault(thread_id, Thread(id=thread_id))
    history = list(thread.messages)

    async def event_source():
        assistant_text = ""
        async for event in run_agent(
            user_message=req.message,
            history=history,
            thread_id=thread_id,
            provider=req.provider,
            model=req.model,
        ):
            yield SSEEncoder.encode(event)
            if event.type == "TEXT_MESSAGE_CONTENT":
                assistant_text += event.raw_event.get("delta", "")
            if event.type == "RUN_FINISHED":
                thread.messages.append({"role": "user", "content": req.message})
                if assistant_text:
                    thread.messages.append({"role": "assistant", "content": assistant_text})
        yield SSEEncoder.done()

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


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
