"""后训练数据采集底座（M1，方案见 docs/后训练数据与模型自进化方案.md）。

职责（采集 + 反馈 + 偏好对落盘，全部 append-only JSONL，独立于 Redis TTL）：
- capture_run：run_agent 收尾 hook，全量 OpenAI 格式 messages + 元数据 → .data/raw/raw-YYYY-MM-DD.jsonl
- record_feedback：前端 👍/👎 反馈 → .data/feedback.jsonl（自动回查并内嵌该 run 的 messages，
  让反馈记录自包含，M2 curate 无需再关联）
- record_compare_run / record_pair_choice：双答案对比采集（按用户分组，只记主动点选）
  → raw JSONL（type=compare, status=pending_choice）+ .data/dpo_pairs.jsonl

设计约束：
- 全部 best-effort：任何采集失败只打日志，绝不影响聊天链路
- 不写任何敏感凭据；用户级 opt-out 由 M2 治理层实现（本层先全量记录）
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from logging_setup import get_logger

log = get_logger(__name__)  # dataset

_DATA_DIR = Path(__file__).parent / ".data"
_RAW_DIR = _DATA_DIR / "raw"
_FEEDBACK_FILE = _DATA_DIR / "feedback.jsonl"
_PAIR_FILE = _DATA_DIR / "dpo_pairs.jsonl"


def _ensure_dirs() -> None:
    _RAW_DIR.mkdir(parents=True, exist_ok=True)


def _append_jsonl(path: Path, record: dict) -> None:
    _ensure_dirs()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def capture_run(
    *,
    run_id: str,
    user_id: str,
    thread_id: str,
    agent_id: str,
    provider: str,
    model: str,
    status: str,
    messages: list[dict],
    intent: dict | None = None,
    duration_ms: float | None = None,
    auto_model: bool = False,
    rounds: int = 1,
) -> bool:
    """run_agent 收尾采集：全量 messages + 元数据落盘（status: OK/ERROR/MAX_ROUNDS）。"""
    try:
        rec = {
            "type": "run",
            "run_id": run_id,
            "user_id": user_id,
            "thread_id": thread_id,
            "agent_id": agent_id,
            "provider": provider,
            "model": model,
            "auto_model": auto_model,
            "status": status,
            "intent": intent,
            "rounds": rounds,
            "duration_ms": duration_ms,
            "ts": round(time.time(), 3),
            "messages": messages,
        }
        _append_jsonl(_RAW_DIR / f"raw-{time.strftime('%Y-%m-%d')}.jsonl", rec)
        log.info("数据采集落盘 runId=%s status=%s messages=%d", run_id, status, len(messages))
        return True
    except Exception as e:
        log.warning("数据采集失败（不影响聊天链路）runId=%s: %s", run_id, e)
        return False


def find_run_record(run_id: str, lookback_days: int = 3) -> dict | None:
    """按 run_id 回查原始记录（近 N 天的 raw 文件，新的优先）。"""
    for offset in range(lookback_days):
        day = time.strftime("%Y-%m-%d", time.localtime(time.time() - offset * 86400))
        path = _RAW_DIR / f"raw-{day}.jsonl"
        for rec in reversed(_read_jsonl(path)):
            if rec.get("run_id") == run_id:
                return rec
    return None


def record_feedback(
    *,
    run_id: str,
    user_id: str,
    thread_id: str,
    rating: str,
    comment: str = "",
) -> bool:
    """👍/👎 反馈：落盘并内嵌该 run 的 messages（自包含，供 M2 构造偏好对）。"""
    try:
        if rating not in ("up", "down"):
            raise ValueError(f"非法 rating: {rating}")
        src = find_run_record(run_id)
        rec = {
            "run_id": run_id,
            "user_id": user_id,
            "thread_id": thread_id,
            "rating": rating,
            "comment": comment[:200],
            "ts": round(time.time(), 3),
            "run_found": src is not None,
            "messages": (src or {}).get("messages", []),
            "model": (src or {}).get("model"),
            "provider": (src or {}).get("provider"),
            "agent_id": (src or {}).get("agent_id"),
        }
        _append_jsonl(_FEEDBACK_FILE, rec)
        log.info("反馈落盘 runId=%s rating=%s run_found=%s", run_id, rating, rec["run_found"])
        return True
    except Exception as e:
        log.warning("反馈落盘失败 runId=%s: %s", run_id, e)
        return False


def record_compare_run(
    *,
    run_id: str,
    user_id: str,
    thread_id: str,
    message: str,
    history: list[dict],
    candidates: list[dict],
) -> bool:
    """双答案对比采集登记（status=pending_choice；用户点选后由 record_pair_choice 落终态）。"""
    try:
        rec = {
            "type": "compare",
            "run_id": run_id,
            "user_id": user_id,
            "thread_id": thread_id,
            "status": "pending_choice",
            "message": message,
            "history": history[-12:],
            "candidates": candidates,
            "ts": round(time.time(), 3),
        }
        _append_jsonl(_RAW_DIR / f"raw-{time.strftime('%Y-%m-%d')}.jsonl", rec)
        log.info("对比采集登记 runId=%s candidates=%s", run_id, [c.get("model") for c in candidates])
        return True
    except Exception as e:
        log.warning("对比采集登记失败 runId=%s: %s", run_id, e)
        return False


def record_pair_choice(
    *,
    run_id: str,
    user_id: str,
    thread_id: str,
    message: str,
    chosen: dict,
    rejected: dict,
) -> bool:
    """用户主动点选 → (chosen, rejected) 偏好对落盘。只记用户显式点选，无隐式推断。"""
    try:
        rec = {
            "run_id": run_id,
            "user_id": user_id,
            "thread_id": thread_id,
            "message": message,
            "chosen": chosen,
            "rejected": rejected,
            "source": "compare_pick",
            "ts": round(time.time(), 3),
        }
        _append_jsonl(_PAIR_FILE, rec)
        # raw 层同步更新终态（追加一条 done，append-only 不改历史）
        _append_jsonl(_RAW_DIR / f"raw-{time.strftime('%Y-%m-%d')}.jsonl", {
            "type": "compare", "run_id": run_id, "user_id": user_id,
            "status": "chosen", "chosen_id": chosen.get("id"),
            "chosen_model": chosen.get("model"), "rejected_model": rejected.get("model"),
            "ts": round(time.time(), 3),
        })
        log.info("偏好对落盘 runId=%s chosen=%s rejected=%s", run_id, chosen.get("model"), rejected.get("model"))
        return True
    except Exception as e:
        log.warning("偏好对落盘失败 runId=%s: %s", run_id, e)
        return False


def stats() -> dict:
    """采集量概览（供后续管理页/测试使用）。"""
    raw = []
    for p in sorted(_RAW_DIR.glob("raw-*.jsonl")) if _RAW_DIR.exists() else []:
        raw.extend(_read_jsonl(p))
    feedback = _read_jsonl(_FEEDBACK_FILE)
    pairs = _read_jsonl(_PAIR_FILE)
    runs = [r for r in raw if r.get("type") == "run"]
    compares = [r for r in raw if r.get("type") == "compare"]
    return {
        "runs": len(runs),
        "runs_ok": sum(1 for r in runs if r.get("status") == "OK"),
        "compares": len(compares),
        "compares_pending": sum(1 for r in compares if r.get("status") == "pending_choice"),
        "feedback": len(feedback),
        "feedback_up": sum(1 for r in feedback if r.get("rating") == "up"),
        "feedback_down": sum(1 for r in feedback if r.get("rating") == "down"),
        "feedback_enriched": sum(1 for r in feedback if r.get("run_found")),
        "dpo_pairs": len(pairs),
    }
