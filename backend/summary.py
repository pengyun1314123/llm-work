"""会话摘要 / 经历记忆：把一整段多轮对话压成「聊过什么」的客观摘要。

与「事实画像记忆」（memory.py + mem0，只收稳定事实）严格分离：
- 画像记忆回答「用户是谁」：城市、偏好、职业等长期稳定事实，宁缺毋滥；
- 会话摘要回答「聊过什么」：一段对话的主题与话题轨迹，用于跨会话回溯与上下文衔接。

触发（满足任一即生成，且只生成一次）：
- 当前会话聊满 SUMMARY_ROUNDS 轮（user 消息数达到 5）；
- 用户切换新对话时，对刚离开的旧会话补生成。

模型不可用时降级为拼接用户消息要点，保证回溯始终可读。
"""
from __future__ import annotations

import re

from gateway import chat_once
from logging_setup import get_logger

log = get_logger(__name__)

SUMMARY_ROUNDS = 5        # 与标题触发一致
MAX_SUMMARY_CHARS = 200   # 摘要最大长度
MIN_INJECT_RELEVANCE = 0.06  # 跨会话注入的最小 bigram Jaccard 相关度
MAX_INJECT_SUMMARIES = 2     # 单次最多注入的过往摘要条数

SUMMARY_PROMPT = """把下面这段对话压缩成一段「聊过什么」的客观摘要，方便用户日后回看。

要求：
- 只输出摘要本身，不要标题、引号、序号或解释；
- 60 字以内，用一两句话概括对话主题与聊到的具体话题/兴趣点
  （如"聊了华科校园游览与通识课旁听，询问了历史类通识课的时间地点"）；
- 只描述对话内容本身，不要把临时提问写成"用户长期喜欢/用户是…"这类稳定画像事实；
- 若对话零散无明确主题，按时间顺序概括主要聊了哪几件事。

对话（最多取前 16 条）：
{messages}
"""


def fallback_summary(messages: list[dict]) -> str:
    """降级摘要：拼接前几条用户消息的核心短语。"""
    msgs = []
    for m in messages or []:
        if m.get("role") == "user":
            t = re.sub(r"\s+", " ", str(m.get("content", ""))).strip()
            if t:
                msgs.append(t[:40])
        if len(msgs) >= 4:
            break
    if not msgs:
        return ""
    raw = "；".join(msgs)
    return (raw[:MAX_SUMMARY_CHARS] + "…") if len(raw) > MAX_SUMMARY_CHARS else raw


async def generate_summary(messages: list[dict]) -> str:
    """生成会话摘要；模型失败时降级为拼接用户消息要点。"""
    if not messages:
        return ""
    snippet = "\n".join(
        f"{m.get('role', '?')}: {str(m.get('content', ''))[:160]}"
        for m in messages[:16]
    )
    try:
        msg = await chat_once(
            "deepseek",
            [{"role": "system", "content": SUMMARY_PROMPT.format(messages=snippet)}],
            temperature=0.0,
            timeout=15,
        )
        raw = (msg.get("content") or "").strip()
        raw = re.sub(r"\s+", " ", raw).splitlines()[0].strip()
        raw = re.sub(r"^(摘要|总结)[:：]\s*", "", raw)
        raw = raw.strip(' \t"\'「」『』《》〈〉。.!！,，;；:：、~～-')
        if raw:
            return raw[:MAX_SUMMARY_CHARS]
    except Exception as e:
        log.warning("会话摘要模型生成失败（降级为用户消息要点）: %s", e)
    return fallback_summary(messages)


def _bigrams(text: str) -> set[str]:
    s = re.sub(r"\s+", "", str(text or "").lower())
    return {s[i:i + 2] for i in range(len(s) - 1)}


def relevance(query: str, summary: str) -> float:
    """零成本 bigram Jaccard 相关度，用于跨会话摘要的轻量筛选。"""
    a, b = _bigrams(query), _bigrams(summary)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def match_summaries(query: str, items: list[dict]) -> list[dict]:
    """从过往会话摘要中选出与当前消息相关的若干条（不调模型、不碰向量库）。

    items: [{"threadId": str, "title": str, "summary": str, "createdAt": float}]
    返回按相关度降序、达到 MIN_INJECT_RELEVANCE 的前 MAX_INJECT_SUMMARIES 条。
    """
    scored = []
    for it in items or []:
        s = it.get("summary") or ""
        if not s:
            continue
        r = relevance(query, s)
        if r >= MIN_INJECT_RELEVANCE:
            scored.append({**it, "relevance": round(r, 3)})
    scored.sort(key=lambda x: -x["relevance"])
    return scored[:MAX_INJECT_SUMMARIES]
