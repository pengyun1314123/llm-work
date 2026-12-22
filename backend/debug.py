"""调试系统：登录用户查看与自己相关的运行时状态。

仅登录用户可用（匿名访问一律 401）。提供三类视角：
1. 用户档案 /api/debug/profile：长期记忆数量、会话数、RAG 文档、定时任务、插件、个人成本。
2. 长期记忆 /api/debug/memory：mem0 中该用户全部记忆条目（跨会话持久）。
3. 会话视角 /api/debug/threads 与 /api/debug/threads/{tid}：
   - 短期记忆 = 会话消息列表（Thread.messages，内存态）
   - 会话上下文结构体 = 复刻 orchestrator 的组上下文逻辑，
     展示"下次调用模型时实际会构造的 messages 结构"
     （system prompt + 插件增量 + 记忆注入 + 最近 12 条窗口）。

app.py 通过 init_debug(threads_store) 注入会话存储，避免循环导入。
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Header, HTTPException

from auth import user_from_header, User
from config import AGENTS
from memory import all_facts_detail, search_facts
import memory as memory_mod
import plugins
import scheduler
import rag
from routing_policy import cost_summary

router = APIRouter(prefix="/api/debug", tags=["debug"])

_threads_store: dict | None = None


def init_debug(threads: dict) -> None:
    """app.py 启动时注入内存会话存储（scoped key -> Thread）。"""
    global _threads_store
    _threads_store = threads


def _dbg_user(authorization: str | None = Header(default=None)) -> User:
    u = user_from_header(authorization)
    if not u:
        raise HTTPException(401, "调试系统需要登录后使用（alice/bob/carol/dave/admin）")
    return u


def _scoped(user_id: str, thread_id: str) -> str:
    return f"{user_id}::{thread_id}"


def _user_threads(user_id: str) -> list[dict]:
    if not _threads_store:
        return []
    prefix = user_id + "::"
    if hasattr(_threads_store, "for_user"):
        pairs = list(_threads_store.for_user(user_id))
    else:
        pairs = [(k, t) for k, t in _threads_store.items() if k.startswith(prefix)]
    return [
        {
            "id": key.removeprefix(prefix),
            "scopedKey": key,
            "createdAt": t.created_at,
            "messageCount": len(t.messages),
            "title": getattr(t, "title", ""),
            "summary": getattr(t, "summary", ""),
        }
        for key, t in sorted(pairs, key=lambda x: -x[1].created_at)
    ]


def _context_preview(user_id: str, messages: list[dict], agent_id: str = "general", query: str = "") -> dict:
    """复刻 orchestrator 的上下文组装逻辑（不含工具定义细节），供调试展示。"""
    agent = AGENTS.get(agent_id, AGENTS["general"])
    last_user = query or next(
        (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), ""
    )
    # 长期记忆检索（与 chat 时的 search_facts(user_id, message, 5) 一致）
    try:
        memories = search_facts(user_id, last_user or "你好", 5)
    except Exception as e:
        memories = []
        memories_error = str(e)[:120]
    else:
        memories_error = None

    system_prompt = agent.system_prompt
    # 插件增量
    try:
        addons = plugins.enabled_prompt_addons(user_id)
    except Exception:
        addons = []
    if addons:
        system_prompt += "\n\n[已启用插件能力]\n" + "\n".join(addons)
    # 记忆注入
    if memories:
        mem_block = "\n".join(f"- {m}" for m in memories)
        system_prompt += (f"\n\n以下是关于该用户的已知记忆，请酌情参考：\n{mem_block}"
                          "\n（注：以上为历史画像，若与用户当前对话冲突，以当前对话为准。）")
    pending = memory_mod.pending_clarification(user_id)
    if pending:
        system_prompt += "\n\n" + pending

    # 历史窗口：orchestrator 取最近 12 条
    window = [
        {"role": m.get("role"), "content": str(m.get("content", ""))}
        for m in (messages or [])[-12:]
    ]
    next_messages = [{"role": "system", "content": system_prompt}] + window
    if query:
        next_messages.append({"role": "user", "content": query})

    return {
        "说明": "以下为下次调用模型时实际构造的 messages 结构（system + 最近12条历史窗口[+新消息]）",
        "agent": {"id": agent.id, "name": agent.name, "preferred_provider": agent.preferred_provider},
        "willInjectMemories": memories,
        "pendingClarification": pending,
        "memorySearchError": memories_error,
        "pluginAddons": addons,
        "historyWindow": {"used": len(window), "max": 12, "totalStored": len(messages or [])},
        "nextCallMessages": next_messages,
        "estimatedPromptChars": sum(len(m["content"]) for m in next_messages),
    }


@router.get("/profile")
async def profile(user: User = Depends(_dbg_user)):
    """用户档案：与该用户相关的一切运行时信息总览。"""
    uid = user.id
    try:
        facts_detail = await asyncio.to_thread(all_facts_detail, uid)
    except Exception:
        facts_detail = []

    rag_info: dict = {}
    try:
        rag_info = await asyncio.to_thread(rag.stats, uid)
    except Exception as e:
        rag_info = {"error": str(e)[:120]}

    cost = cost_summary(limit=2000, user_id=uid)
    enabled_plugins = [p["id"] for p in plugins.catalog(uid) if p.get("enabled")]

    import episodic
    return {
        "user": {"userId": uid, "name": user.name, "authenticated": True},
        "threads": {"count": len(_user_threads(uid)), "items": _user_threads(uid)},
        "episodicMemory": episodic.stats(uid),
        "longTermMemory": {
            "count": len(facts_detail),
            "activeCount": sum(1 for f in facts_detail if not f["superseded"]),
            "supersededCount": sum(1 for f in facts_detail if f["superseded"]),
            "pendingConflicts": len(memory_mod.get_pending(uid)),
            "provider": "mem0 + Qdrant(.mem0_data)",
            "avgScore": round(sum(f["score"] for f in facts_detail) / len(facts_detail), 3) if facts_detail else 0,
            "seedCount": sum(1 for f in facts_detail if f["seed"]),
        },
        "rag": rag_info,
        "schedules": scheduler.list_schedules(uid),
        "pluginsEnabled": enabled_plugins,
        "cost": cost,
    }


@router.get("/memory")
async def long_term_memory(user: User = Depends(_dbg_user)):
    """长期记忆全量列表（含权重/使用次数/最后使用时间，按权重降序）。"""
    uid = user.id
    try:
        items = await asyncio.to_thread(all_facts_detail, uid)
    except Exception as e:
        raise HTTPException(502, f"记忆库读取失败：{e}")
    return {
        "userId": uid,
        "count": len(items),
        "storage": "Qdrant local @ backend/.mem0_data（embedding: 智谱 embedding-3）",
        "governance": {
            "minFactConfidence": memory_mod.MIN_FACT_CONFIDENCE,
            "minInjectConfidence": memory_mod.MIN_INJECT_CONFIDENCE,
            "pendingConflicts": memory_mod.get_pending(uid),
            "pendingClarification": memory_mod.pending_clarification(uid),
            "说明": "写入前规则闸门+LLM 事实性/置信度准入；矛盾且非明确纠正 → 登记待澄清、不自动覆盖；"
                    "确认纠正的旧事实标 superseded 留审计；注入按 相关度×置信度×权重×时效 筛选",
        },
        "forgetPolicy": {
            "model": "score + reinforcement + time decay（指数遗忘，半衰期）",
            "halfLifeDays": memory_mod.HALF_LIFE_DAYS,
            "forgetThreshold": memory_mod.FORGET_THRESHOLD,
            "boostPerUse": memory_mod.BOOST_PER_USE,
            "scoreCap": memory_mod.SCORE_CAP,
            "seedFloor": memory_mod.SEED_FLOOR,
            "说明": "检索命中 → score+0.15（强化）；闲置按半衰期衰减；普通记忆 <0.15 删除；种子记忆地板 0.3",
        },
        "items": items,
    }


@router.delete("/memory/{item_id}")
async def delete_long_term_memory(item_id: str, user: User = Depends(_dbg_user)):
    """删除当前用户的一条长期记忆（按 Qdrant point id，严格校验归属）。"""
    try:
        ok = await asyncio.to_thread(memory_mod.delete_fact, user.id, item_id)
    except Exception as e:
        raise HTTPException(502, f"记忆删除失败：{e}")
    if not ok:
        raise HTTPException(404, "记忆条目不存在或不属于当前用户")
    return {"deleted": item_id, "userId": user.id}


@router.get("/threads")
async def debug_threads(user: User = Depends(_dbg_user)):
    """当前用户的会话列表（短期记忆所在容器）。"""
    return {"userId": user.id, "threads": _user_threads(user.id)}


@router.get("/episodes")
async def debug_episodes(user: User = Depends(_dbg_user)):
    """分层记忆（L0/L1/L2/L3）：统计 + episode 列表 + 检索策略。"""
    import episodic
    return {
        "userId": user.id,
        "stats": episodic.stats(user.id),
        "items": episodic.list_episodes(user.id),
    }


@router.get("/threads/{thread_id}")
async def thread_detail(thread_id: str, agent_id: str = "general", user: User = Depends(_dbg_user)):
    """单个会话调试详情：短期记忆消息 + 下次调用的上下文结构体。

    agent_id：上下文预览使用的 Agent（默认 general，可传其他 id 对比不同 Agent 的 system prompt）。
    """
    uid = user.id
    key = _scoped(uid, thread_id)
    thread = (_threads_store or {}).get(key)
    if not thread:
        raise HTTPException(404, f"会话不存在：{thread_id}（会话是内存态，后端重启后清空）")

    messages = thread.messages
    preview = _context_preview(uid, messages, agent_id)
    return {
        "thread": {
            "id": thread_id,
            "scopedKey": key,
            "createdAt": thread.created_at,
            "messageCount": len(messages),
            "storage": "内存（app._threads；演示态，重启清空，可换 Redis）",
        },
        # 短期记忆：会话消息时间线
        "shortTermMemory": {
            "description": "会话消息列表 = 短期记忆（每轮结束后由 app 写入 user + assistant 两条）",
            "messages": messages,
        },
        # 会话上下文结构体
        "contextStruct": preview,
    }
