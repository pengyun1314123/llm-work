"""会话标题自动生成：用轻量模型总结对话主题，只生成一次（生成后锁定）。

触发条件（满足任一即生成，且只生成一次）：
- 当前会话聊满 TITLE_ROUNDS 轮（user 消息数达到 5）；
- 用户切换新对话时，对刚离开的旧会话补生成。

模型不可用时降级为第一条用户消息的前缀，保证列表始终可读。
"""
from __future__ import annotations

import re

from gateway import chat_once
from logging_setup import get_logger

log = get_logger(__name__)

TITLE_ROUNDS = 5       # user 消息数达到 5 → 提前生成标题
MAX_TITLE_CHARS = 24   # 标题最大长度（含降级截断）

TITLE_PROMPT = """根据下面的对话内容，为这个会话生成一个简短的中文标题，方便用户日后在会话列表中回看。

要求：
- 只输出标题本身，不要引号、序号、标点结尾、解释或"对话"等前缀；
- 12 字以内，概括本会话的核心主题（如"Python 异步爬虫实现""RAG 检索方案讨论"）；
- 若对话内容零散无明确主题，用第一条用户提问的核心词概括。

对话（最多取前 8 条）：
{messages}
"""


def fallback_title(messages: list[dict]) -> str:
    """降级标题：取第一条用户消息，截断到 MAX_TITLE_CHARS。"""
    for m in messages or []:
        if m.get("role") == "user":
            t = re.sub(r"\s+", " ", str(m.get("content", ""))).strip()
            if not t:
                continue
            return (t[:MAX_TITLE_CHARS] + "…") if len(t) > MAX_TITLE_CHARS else t
    return "新对话"


async def generate_title(messages: list[dict]) -> str:
    """总结会话标题；模型调用失败时降级为首条用户消息前缀。"""
    if not messages:
        return "新对话"
    snippet = "\n".join(
        f"{m.get('role', '?')}: {str(m.get('content', ''))[:200]}"
        for m in messages[:8]
    )
    try:
        msg = await chat_once(
            "deepseek",
            [{"role": "system", "content": TITLE_PROMPT.format(messages=snippet)}],
            temperature=0.0,
            timeout=15,
        )
        raw = (msg.get("content") or "").strip()
        raw = re.sub(r"\s+", " ", raw).splitlines()[0].strip()
        # 去掉可能的"标题："前缀，以及首尾引号/书名号/句末标点
        raw = re.sub(r"^标题[:：]\s*", "", raw)
        raw = raw.strip(' \t"\'「」『』《》〈〉。.!！,，;；:：、~～-')
        if raw:
            return raw[:MAX_TITLE_CHARS]
    except Exception as e:
        log.warning("会话标题模型生成失败（降级为首条用户消息）: %s", e)
    return fallback_title(messages)
