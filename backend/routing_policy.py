"""智能选模与成本控制。

- 按消息复杂度（长度/代码/数学/推理/多轮）自动选 provider + model。
- 统计每轮 token 与估算成本，落盘到 .traces/costs.jsonl，暴露汇总接口。
- 单价为估算常量（人民币/百万 token），可按实际账单在 PRICING 中调整；
  输出中始终标注 "estimated"。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

# 估算单价：元 / 百万 token（input, output）。仅用于成本看板，非精确计费。
PRICING: dict[str, dict[str, tuple[float, float]]] = {
    "deepseek": {
        "deepseek-chat": (2.0, 8.0),
        "deepseek-reasoner": (4.0, 16.0),
    },
    "zhipu": {
        "glm-4-flash": (0.1, 0.1),
        "glm-4.5-flash": (0.5, 0.5),
        "glm-4-plus": (50.0, 50.0),
    },
}

_COST_FILE = Path(__file__).parent / ".traces" / "costs.jsonl"

# 复杂度信号（正则）
_CODE_RE = re.compile(r"代码|函数|class |def |import |bug|调试|重构|算法|接口|sql|python|javascript", re.I)
_MATH_RE = re.compile(r"计算|统计|公式|求导|证明|积分|概率|矩阵|多少|\d+\s*[\+\*\-\/]\s*\d+", re.I)
_REASON_RE = re.compile(r"推理|分析|为什么|对比|权衡|深入|详细|步骤|架构|设计|规划", re.I)


def estimate_tokens(text: str) -> int:
    """粗略 token 估算：中文约 1 字/token，英文约 4 字符/token。"""
    if not text:
        return 0
    cn = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cn
    return cn + other // 4 + 1


def analyze_complexity(message: str, history_len: int = 0) -> dict:
    """返回复杂度评分与信号。score 越高越需要强模型。"""
    score = 0.0
    signals: list[str] = []
    length = len(message)
    if length > 400:
        score += 0.3; signals.append("长输入")
    elif length > 120:
        score += 0.12; signals.append("中等输入")
    if _CODE_RE.search(message):
        score += 0.3; signals.append("代码")
    if _MATH_RE.search(message):
        score += 0.2; signals.append("数学")
    if _REASON_RE.search(message):
        score += 0.25; signals.append("推理")
    if history_len > 6:
        score += 0.1; signals.append("多轮上下文")
    score = min(1.0, score)
    tier = "high" if score >= 0.55 else ("mid" if score >= 0.25 else "low")
    return {"score": round(score, 2), "tier": tier, "signals": signals}


def select_model(message: str, history_len: int = 0) -> dict:
    """复杂度 → 选模决策。返回 provider/model/tier/reason。"""
    c = analyze_complexity(message, history_len)
    tier = c["tier"]
    if tier == "high":
        provider, model = "deepseek", "deepseek-reasoner"
        reason = "复杂任务 → 推理模型"
    elif tier == "mid":
        provider, model = "deepseek", "deepseek-chat"
        reason = "中等任务 → 通用模型"
    else:
        provider, model = "zhipu", "glm-4-flash"
        reason = "简单任务 → 轻量模型（省钱）"
    return {
        "provider": provider, "model": model, "tier": tier,
        "reason": reason, "complexity": c,
    }


def estimate_cost(provider: str, model: str, input_tokens: int, output_tokens: int) -> dict:
    """返回估算成本（元）。"""
    i_pr, o_pr = PRICING.get(provider, {}).get(model, (0.0, 0.0))
    cost = (input_tokens * i_pr + output_tokens * o_pr) / 1_000_000
    return {
        "provider": provider, "model": model,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "cost_cny": round(cost, 6), "estimated": True,
    }


def record_cost(record: dict):
    if not _COST_FILE.parent.exists():
        _COST_FILE.parent.mkdir()
    rec = dict(record)
    rec.setdefault("ts", round(time.time(), 3))
    with open(_COST_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cost_summary(limit: int = 1000, user_id: str | None = None) -> dict:
    """汇总成本看板数据；user_id 传入时只统计该用户的记录（调试页用）。"""
    if not _COST_FILE.exists():
        return {"total_cny": 0.0, "calls": 0, "by_model": {}, "estimated": True}
    records = []
    for line in _COST_FILE.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if user_id:
        records = [r for r in records if r.get("user_id") == user_id]
    by_model: dict[str, dict] = {}
    total = 0.0
    for r in records:
        key = f"{r.get('provider')}/{r.get('model')}"
        slot = by_model.setdefault(key, {"calls": 0, "cost_cny": 0.0, "tokens": 0})
        slot["calls"] += 1
        slot["cost_cny"] += r.get("cost_cny", 0.0)
        slot["tokens"] += r.get("input_tokens", 0) + r.get("output_tokens", 0)
        total += r.get("cost_cny", 0.0)
    for v in by_model.values():
        v["cost_cny"] = round(v["cost_cny"], 6)
    return {
        "total_cny": round(total, 6), "calls": len(records),
        "by_model": by_model, "estimated": True,
    }
