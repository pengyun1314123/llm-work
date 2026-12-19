"""后训练数据治理层（M2，方案见 docs/后训练数据与模型自进化方案.md）。

管线：raw/反馈/偏好对 → ① 用户 opt-out 过滤 → ② PII/密钥脱敏 → ③ 去重
→ ④ LLM-as-judge 双过评审（答案顺序交换两次，防位置偏置）→ 金标/丢弃分层
→ ⑤ 四格式导出（智谱 SFT / 智谱 DPO / ShareGPT / TRL DPO）。

分层纪律（方案文档定稿）：
- 金标（gold）：人工选择 + judge 两过结论一致 → 进 DPO 训练集
- 丢弃：judge 判 near-tie（两过均 tie）、两过结论不一致（冲突）、judge 调用失败
- 银标（silver）：预留位（冷启动改写对等单一来源数据），导出 tier=all 时包含

API 均仅 admin 可用（数据含用户对话内容）。judge 用 Batch API 半价通道属 M3 优化。
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Header
from fastapi.responses import FileResponse

from logging_setup import get_logger
from auth import user_from_header, verify_token, User
from gateway import chat_once, GatewayError
import dataset

log = get_logger(__name__)  # curate

router = APIRouter(prefix="/api/dataset", tags=["dataset"])

_DATA_DIR = Path(__file__).parent / ".data"
_CURATED_DIR = _DATA_DIR / "curated"
_EXPORT_DIR = _DATA_DIR / "exports"
_OPTOUT_FILE = _DATA_DIR / "optout.json"

SFT_FILE = _CURATED_DIR / "sft.jsonl"
DPO_FILE = _CURATED_DIR / "dpo_pairs.jsonl"


def _admin_user(authorization: str | None = Header(default=None)) -> User:
    u = user_from_header(authorization)
    if not u or u.id != "admin":
        raise HTTPException(403, "数据治理仅 admin 账号可用（可查看导出全量对话数据）")
    return u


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


# ================= ① 用户 opt-out =================

def _load_optout() -> list[str]:
    if not _OPTOUT_FILE.exists():
        return []
    try:
        return json.loads(_OPTOUT_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def set_optout(user_id: str, opt_out: bool) -> list[str]:
    """settings 写 trainingOptOut 时同步维护（backend 无关的名单文件）。"""
    lst = [u for u in _load_optout() if u != user_id]
    if opt_out:
        lst.append(user_id)
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    _OPTOUT_FILE.write_text(json.dumps(lst, ensure_ascii=False), encoding="utf-8")
    return lst


def _excluded(uid: str) -> bool:
    return uid in _load_optout()


# ================= ② PII / 密钥脱敏 =================

_SCRUB_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[已脱敏:邮箱]"),
    (re.compile(r"\b1[3-9]\d{9}\b"), "[已脱敏:手机号]"),
    (re.compile(r"\b\d{17}[\dXx]\b"), "[已脱敏:身份证号]"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._-]{20,})\b"), "[已脱敏:API密钥]"),
    (re.compile(r"\b\d{16,19}\b"), "[已脱敏:卡号]"),
    (re.compile(r"\b(?:api[_-]?key|token|secret)\s*[=:]\s*\S{8,}", re.IGNORECASE), "[已脱敏:凭证]"),
]


def scrub_text(text: str) -> tuple[str, int]:
    """返回 (脱敏后文本, 命中条数)。"""
    hits = 0
    for pat, repl in _SCRUB_RULES:
        text, n = pat.subn(repl, text)
        hits += n
    return text, hits


def scrub_messages(messages: list[dict]) -> tuple[list[dict], int]:
    total = 0
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str) and c:
            c2, n = scrub_text(c)
            total += n
            out.append({**m, "content": c2})
        else:
            out.append(m)
    return out, total


# ================= ③ 去重 =================

def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", (text or ""))[:120]


# ================= ④ LLM-as-judge 双过评审 =================

_JUDGE_SYSTEM = (
    "你是严格、中立回答质量评审。比较同一问题的两个候选回答，只依据：事实正确性、"
    "与问题的相关性、完整性、表达清晰度。输出 JSON：{\"winner\":\"A\"|\"B\"|\"tie\",\"reason\":\"一句话理由\"}。"
    "两者质量接近难分高下时必须判 tie，不要强行二选一。只输出 JSON。"
)


def _parse_judge_reply(reply: str) -> dict:
    m = re.search(r"\{.*\}", (reply or "").replace("\n", " "), re.S)
    if not m:
        raise ValueError(f"judge 未返回 JSON: {(reply or '')[:120]}")
    d = json.loads(m.group(0))
    w = d.get("winner", "")
    if w not in ("A", "B", "tie"):
        raise ValueError(f"judge winner 非法: {w}")
    return {"winner": w, "reason": str(d.get("reason", ""))[:200]}


async def _judge_once(provider: str, model: str | None, message: str, a_text: str, b_text: str) -> dict:
    reply = await chat_once(
        provider,
        [
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": (
                f"问题：\n{message}\n\n回答A：\n{a_text}\n\n回答B：\n{b_text}\n\n请输出评审 JSON。"
            )},
        ],
        model,
        temperature=0.0,
        timeout=60.0,
    )
    return _parse_judge_reply(str(reply.get("content", "")))


async def judge_pair(provider: str, model: str | None, message: str, chosen_text: str, rejected_text: str) -> dict:
    """双过评审（交换顺序防位置偏置）。返回 {tier, verdicts}。

    - 两过均判人工 chosen 获胜 → gold
    - 两过均 tie → near_tie（丢弃）
    - 两过结论不一致 → conflict（丢弃）
    - 调用/解析失败 → judge_error（丢弃，不猜）
    """
    verdicts = []
    for a_text, b_text, label in ((chosen_text, rejected_text, "chosen=A"), (rejected_text, chosen_text, "chosen=B(swapped)")):
        try:
            r = await _judge_once(provider, model, message, a_text, b_text)
            verdicts.append({**r, "pass": label})
        except (GatewayError, ValueError, json.JSONDecodeError) as e:
            return {"tier": "judge_error", "error": str(e)[:200], "verdicts": verdicts}
    w1, w2 = verdicts[0]["winner"], verdicts[1]["winner"]
    # pass1: A=chosen；pass2 交换后 A=rejected → 人工 chosen 获胜即 pass1=A 且 pass2=B
    if w1 == "A" and w2 == "B":
        tier = "gold"
    elif w1 == "tie" and w2 == "tie":
        tier = "near_tie"
    else:
        tier = "conflict"
    return {"tier": tier, "verdicts": verdicts}


# ================= 治理主管线 =================

async def run_curate(judge: bool = True, judge_provider: str = "deepseek",
                     judge_model: str | None = None, limit: int | None = None) -> dict:
    """全量治理：SFT 候选（👍 反馈）+ DPO 对（对比点选）→ 脱敏/去重/judge 分层。"""
    excluded_users = _load_optout()
    scrub_hits = 0
    sft: list[dict] = []
    seen_sft: set[str] = set()

    # --- SFT 候选：👍 反馈（run_found 且含完整 messages）---
    for fb in _read_jsonl(dataset._FEEDBACK_FILE):
        if fb.get("rating") != "up" or not fb.get("run_found") or not fb.get("messages"):
            continue
        if fb.get("user_id") in excluded_users:
            continue
        # 文本轮次（过滤 system/tool 角色），至少一轮 user+assistant
        msgs = [m for m in fb["messages"] if m.get("role") in ("user", "assistant") and m.get("content")]
        if len(msgs) < 2:
            continue
        key = _norm_key(next(m["content"] for m in msgs if m["role"] == "user"))
        if key in seen_sft:
            continue
        seen_sft.add(key)
        msgs2, hits = scrub_messages(msgs)
        scrub_hits += hits
        sft.append({"messages": msgs2, "user_id": fb.get("user_id"),
                    "run_id": fb.get("run_id"), "source": "feedback_up"})

    # --- DPO 对：对比采集点选 ---
    pairs_raw = [p for p in _read_jsonl(dataset._PAIR_FILE) if p.get("source") == "compare_pick"]
    seen_pair: set[str] = set()
    pairs: list[dict] = []
    for p in pairs_raw:
        if p.get("user_id") in excluded_users:
            continue
        key = _norm_key(p.get("message", "")) + "|" + p.get("user_id", "")
        if key in seen_pair:
            continue
        seen_pair.add(key)
        msg2, h1 = scrub_text(p.get("message", ""))
        ch2, h2 = scrub_text(p["chosen"]["text"])
        rj2, h3 = scrub_text(p["rejected"]["text"])
        scrub_hits += h1 + h2 + h3
        pairs.append({
            "run_id": p.get("run_id"), "user_id": p.get("user_id"),
            "message": msg2,
            "chosen": {**p["chosen"], "text": ch2},
            "rejected": {**p["rejected"], "text": rj2},
            "source": p.get("source"),
        })

    # --- judge 评审 ---
    judge_stats = {"enabled": judge, "gold": 0, "near_tie": 0, "conflict": 0, "judge_error": 0, "skipped": 0}
    targets = pairs if limit is None else pairs[:limit]
    judge_stats["skipped"] = len(pairs) - len(targets)
    if judge and targets:
        sem = asyncio.Semaphore(3)

        async def _judge_one(rec: dict) -> None:
            async with sem:
                res = await judge_pair(judge_provider, judge_model, rec["message"],
                                       rec["chosen"]["text"], rec["rejected"]["text"])
            rec["judge"] = {"tier": res["tier"], "verdicts": res.get("verdicts", []), "provider": judge_provider}
            judge_stats[res["tier"]] = judge_stats.get(res["tier"], 0) + 1

        await asyncio.gather(*[_judge_one(r) for r in targets])
    elif not judge:
        for r in targets:
            r["judge"] = {"tier": "unjudged", "provider": ""}

    # --- 落盘 curated（按实际路径建目录，便于测试注入临时路径）---
    SFT_FILE.parent.mkdir(parents=True, exist_ok=True)
    DPO_FILE.parent.mkdir(parents=True, exist_ok=True)
    SFT_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft), encoding="utf-8")
    DPO_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pairs), encoding="utf-8")
    summary = {
        "opted_out_users": excluded_users,
        "scrub_hits": scrub_hits,
        "sft_candidates": len(sft),
        "pairs_total": len(pairs),
        "judge": judge_stats,
        "ts": round(time.time(), 3),
    }
    log.info("治理完成 sft=%d pairs=%d judge=%s scrub_hits=%d", len(sft), len(pairs), judge_stats, scrub_hits)
    return summary


# ================= ⑤ 导出 =================

_EXPORTERS = {}


def _exporter(name: str):
    def deco(fn):
        _EXPORTERS[name] = fn
        return fn
    return deco


def _sft_turns(messages: list[dict]) -> list[dict] | None:
    """SFT 只保留 user/assistant 文本轮；含 system/tool 的样本不适合导出为纯文本 SFT。"""
    turns = [{"role": m["role"], "content": m["content"]} for m in messages
             if m.get("role") in ("user", "assistant") and m.get("content")]
    if len(turns) < 2 or turns[0]["role"] != "user":
        return None
    return turns


@_exporter("zhipu-sft")
def _export_zhipu_sft(records: list[dict], tier: str) -> list[dict]:
    out = []
    for r in records:
        turns = _sft_turns(r["messages"])
        if turns:
            out.append({"messages": turns})
    return out


@_exporter("zhipu-dpo")
def _export_zhipu_dpo(records: list[dict], tier: str) -> list[dict]:
    out = []
    for r in _tier_filter(records, tier):
        out.append({
            "messages": [{"role": "user", "content": r["message"]}],
            "chosen": [{"role": "assistant", "content": r["chosen"]["text"]}],
            "rejected": [{"role": "assistant", "content": r["rejected"]["text"]}],
        })
    return out


@_exporter("sharegpt")
def _export_sharegpt(records: list[dict], tier: str) -> list[dict]:
    out = []
    for r in records:
        turns = _sft_turns(r["messages"])
        if not turns:
            continue
        out.append({"conversations": [
            {"from": "human" if t["role"] == "user" else "gpt", "value": t["content"]} for t in turns
        ]})
    return out


@_exporter("trl-dpo")
def _export_trl_dpo(records: list[dict], tier: str) -> list[dict]:
    out = []
    for r in _tier_filter(records, tier):
        out.append({"prompt": r["message"], "chosen": r["chosen"]["text"], "rejected": r["rejected"]["text"]})
    return out


def _tier_filter(pairs: list[dict], tier: str) -> list[dict]:
    """gold=仅人工+judge一致；all=gold+银标（unjudged 单一来源）；near_tie/conflict/judge_error 永不导出。"""
    keep = {"gold"}
    if tier == "all":
        keep.add("unjudged")
        keep.add("silver")
    return [p for p in pairs if (p.get("judge") or {}).get("tier") in keep]


def export_dataset(fmt: str, tier: str = "gold") -> dict:
    if fmt not in _EXPORTERS:
        raise HTTPException(400, f"未知导出格式: {fmt}（可选: {sorted(_EXPORTERS)}）")
    is_dpo = "dpo" in fmt
    src = DPO_FILE if is_dpo else SFT_FILE
    if not src.exists():
        raise HTTPException(400, "尚无治理数据，请先执行 POST /api/dataset/curate")
    records = _read_jsonl(src)
    rows = _EXPORTERS[fmt](records, tier)
    _EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"{fmt}_{tier}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    path = _EXPORT_DIR / fname
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    log.info("导出完成 format=%s tier=%s rows=%d file=%s", fmt, tier, len(rows), fname)
    return {"format": fmt, "tier": tier, "rows": len(rows), "file": fname,
            "path": str(path), "bytes": path.stat().st_size}


# ================= API =================

@router.get("/stats")
async def dataset_stats(user: User = Depends(_admin_user)):
    base = dataset.stats()
    curated = {
        "sft_candidates": len(_read_jsonl(SFT_FILE)),
        "dpo_pairs": len(_read_jsonl(DPO_FILE)),
        "dpo_gold": sum(1 for p in _read_jsonl(DPO_FILE) if (p.get("judge") or {}).get("tier") == "gold"),
        "opted_out_users": _load_optout(),
    }
    exports = sorted(f.name for f in _EXPORT_DIR.glob("*.jsonl")) if _EXPORT_DIR.exists() else []
    return {"raw": base, "curated": curated, "exports": exports}


@router.post("/curate")
async def curate(req: dict, user: User = Depends(_admin_user)):
    summary = await run_curate(
        judge=bool(req.get("judge", True)),
        judge_provider=str(req.get("judgeProvider", "deepseek")),
        judge_model=req.get("judgeModel") or None,
        limit=req.get("limit"),
    )
    return {"ok": True, **summary}


@router.get("/export")
async def export(format: str = "zhipu-dpo", tier: str = "gold",
                 user: User = Depends(_admin_user)):
    return export_dataset(format, tier)


@router.get("/download")
async def download(name: str, token: str = "", authorization: str | None = Header(default=None)):
    """导出文件下载：<a href> 无法带 Header，支持 ?token= 查询参数鉴权（同 /api/events 模式）。"""
    u = user_from_header(authorization) or (verify_token(token) if token else None)
    if not u or u.id != "admin":
        raise HTTPException(403, "数据治理仅 admin 账号可用")
    # 路径安全：只允许 exports 目录下的纯文件名
    if "/" in name or ".." in name or not name.endswith(".jsonl"):
        raise HTTPException(400, "非法文件名")
    path = _EXPORT_DIR / name
    if not path.exists():
        raise HTTPException(404, "导出文件不存在")
    return FileResponse(path, media_type="application/jsonl", filename=name)
