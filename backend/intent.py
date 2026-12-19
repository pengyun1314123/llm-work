"""意图路由：用轻量模型把用户问题分类到内置 Agent。

设计要点：
- 意图模型与主对话模型解耦，可用便宜/快的模型（默认 deepseek-chat）。
- 返回结构化的 agent_id + 置信度 + 理由，作为 CUSTOM 事件推给前端可视化。
- 无模型时降级为关键词规则，保证系统永远可用。
"""
from __future__ import annotations

import json
import re

from config import AGENTS
from gateway import GatewayError, chat_once
from logging_setup import get_logger

log = get_logger(__name__)  # intent

ROUTER_PROMPT = """你是意图分类器。根据用户最后一句话，判断应该交给哪个助理处理。

可选助理：
{agents}

只输出 JSON，不要多余文字，格式：
{{"agent_id":"<id>","confidence":0.0-1.0,"reason":"<20字内理由>"}}

用户消息：
{message}
"""


def _rule_route(message: str) -> dict:
    """关键词降级路由。"""
    rules = [
        ("coder", r"代码|编程|函数|bug|调试|报错|python|javascript|java|算法|重构|接口|sql|开发"),
        ("analyst", r"计算|统计|数据|分析|求和|平均|增长率|百分比|公式|多少|算术"),
        ("writer", r"写|润色|翻译|标题|文案|文章|总结|报告|改写成|生成一.*文"),
    ]
    for agent_id, pattern in rules:
        if re.search(pattern, message, re.IGNORECASE):
            return {"agent_id": agent_id, "confidence": 0.7, "reason": "关键词匹配（降级）"}
    return {"agent_id": "general", "confidence": 0.6, "reason": "默认通用助理"}


async def route(message: str, history: list[dict] | None = None) -> dict:
    """返回意图路由结果。history 只取最近若干条，避免超长。"""
    catalog = "\n".join(
        f"- {a.id}: {a.name} - {a.description}" for a in AGENTS.values()
    )
    prompt = ROUTER_PROMPT.format(agents=catalog, message=message[:500])
    msgs = [{"role": "system", "content": prompt}]
    if history:
        for h in history[-4:]:
            msgs.append({"role": h["role"], "content": str(h.get("content", ""))[:200]})

    try:
        msg = await chat_once("deepseek", msgs, temperature=0.0, timeout=20)
        content = msg.get("content", "") or ""
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if m:
            data = json.loads(m.group(0))
            aid = data.get("agent_id", "general")
            if aid not in AGENTS:
                aid = "general"
            result = {
                "agent_id": aid,
                "confidence": float(data.get("confidence", 0.8)),
                "reason": str(data.get("reason", ""))[:40],
            }
            log.debug("意图分类（模型）msg=%.60s -> %s", message[:60], result)
            return result
    except (GatewayError, Exception) as e:
        log.warning("意图分类模型调用失败（降级为关键词规则）: %s", e)
    result = _rule_route(message)
    log.debug("意图分类（规则降级）msg=%.60s -> %s", message[:60], result)
    return result
