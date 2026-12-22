"""长期记忆层：基于 mem0 + 本地 Qdrant，LLM 抽取用 DeepSeek，embedding 用智谱。

- 跨会话记住用户偏好/事实，按 user_id 隔离（多租户基础）。
- 所有 key 从环境变量读取，不落盘。
- 向量库用 Qdrant local 模式（嵌入式，无需外部服务），数据存 backend/.mem0_data。

记忆权重与遗忘（业内标准做法：score + reinforcement + time decay）：
- 每条记忆带权重 score（0~2.0），初始化 0.5（种子记忆 0.8）。
- 强化（reinforcement）：检索命中即"用到了"→ score +0.15、use_count +1、last_used 刷新。
- 遗忘（decay）：定期按半衰期模型衰减 score' = score * 0.5^(闲置天数/14)，
  类似艾宾浩斯遗忘曲线的指数遗忘；普通记忆低于 0.15 删除（彻底遗忘），
  种子记忆（用户画像基础事实）有 0.3 地板权重，不会被删除。
- 衰减由服务启动时 + 每 6 小时的后台任务执行（app.py lifespan 挂载）。
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from mem0 import Memory
from logging_setup import get_logger

log = get_logger(__name__)

_DATA_DIR = Path(__file__).parent / ".mem0_data"
if not _DATA_DIR.exists():
    _DATA_DIR.mkdir()

# ---- 权重/遗忘参数（业内常用取值）----
HALF_LIFE_DAYS = 14.0      # 半衰期：闲置 14 天权重减半（指数遗忘）
FORGET_THRESHOLD = 0.15    # 低于此权重 → 彻底遗忘（删除）
SEED_FLOOR = 0.3           # 种子记忆的权重地板（用户画像基础事实，不删除）
DEFAULT_SCORE = 0.5        # 新记忆初始权重
SEED_SCORE = 0.8           # 种子记忆初始权重
BOOST_PER_USE = 0.15       # 每次被检索使用 +0.15（强化）
SCORE_CAP = 2.0            # 权重上限
MAX_MEMORIES_PER_USER = 200  # 单用户记忆总量上限（超出按权重淘汰最低分，业内容量控制）
MEM_INJECT_MAX_CHARS = 120   # 注入 prompt 时单条记忆截断长度（控制上下文膨胀）
# ---- 准入与冲突治理（写前判事实性/置信度，矛盾先澄清，写后按置信度注入）----
MIN_FACT_CONFIDENCE = 0.6    # 低于此置信度的候选事实不落库（fail-closed）
MIN_INJECT_CONFIDENCE = 0.5  # 低于此置信度的记忆不注入 system prompt
MAX_JUDGE_CANDIDATES = 20    # 传给裁决 LLM 的已有记忆条数（控制 prompt 体积）
PENDING_TTL = 3600           # 待澄清冲突有效期（秒），过期自动作废

# ---- 各账号的初始化种子记忆（合理画像，infer=False 直存不走 LLM 抽取）----
_SEED_MEMORIES: dict[str, list[str]] = {
    "alice": [
        "用户 Alice 是产品经理，常需要数据分析与指标看板",
        "Alice 偏好简洁、结构化的中文回答，喜欢用要点罗列",
        "Alice 最喜欢的颜色是蓝色",
        "Alice 位于北京，工作时间为 9:00-18:00（Asia/Shanghai）",
        "Alice 关心的产品指标：DAU、留存率、转化率",
    ],
    "bob": [
        "用户 Bob 是后端工程师，主力语言 Python 与 SQL",
        "Bob 喜欢直接给可运行的代码示例，解释可以从简",
        "Bob 正在学习机器学习，对模型原理感兴趣",
        "Bob 习惯使用 macOS 与 PyCharm 开发",
    ],
    "carol": [
        "用户 Carol 是自由撰稿人，重视文字质量与风格",
        "Carol 写文案时常需要多个标题备选方案",
        "Carol 常做中英互译，偏好保留原文语气的意译",
        "Carol 的稿费结算在每月 15 日",
    ],
    "dave": [
        "用户 Dave 是创业者，关注增长数据与市场活动效果",
        "Dave 偏好简短的要点式回复，先结论后细节",
        "Dave 的公司有 20 人左右，主要做电商 SaaS",
        "Dave 每周一上午开经营例会，需要提前准备周报",
    ],
    "admin": [
        "管理员 admin 负责平台运维与配置管理",
        "admin 关注系统状态、日志与成本开销",
        "admin 执行变更前需要先在测试环境验证",
    ],
}


def _key(name: str, alt: str | None = None) -> str:
    return os.environ.get(name) or os.environ.get(alt or "", "") or ""


def _build_config() -> dict:
    """构建 mem0 配置。key 在调用时才读环境变量（惰性）——
    服务可能在 lifespan 阶段才从 ~/.bash_profile 补载 key，
    若在 import 时固化会拿到空 key 导致 'Missing credentials'。"""
    zhipu_key = _key("ZAPIKEY", "ZHIPU_API_KEY")
    if not zhipu_key:
        raise RuntimeError(
            "记忆库缺少 embedding 的 API Key：请设置 ZAPIKEY（智谱）环境变量，"
            "或通过 start.sh 启动（会自动从 ~/.bash_profile 加载）"
        )
    return {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "llmwork_mem",
                "path": str(_DATA_DIR),
                "embedding_model_dims": 2048,  # 智谱 embedding-3
            },
        },
        "llm": {
            "provider": "deepseek",
            "config": {
                "model": "deepseek-chat",
                "api_key": _key("DEEPSEEKAPIKEY", "DEEPSEEK_API_KEY"),
                "deepseek_base_url": "https://api.deepseek.com",
                "max_tokens": 800,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": "embedding-3",
                "api_key": zhipu_key,
                "openai_base_url": "https://open.bigmodel.cn/api/paas/v4",
            },
        },
        # 业内标准（mem0 custom_instructions）：抽取只留"关于用户的稳定事实"，
        # 忽略问答流水账 / 临时任务 / 助理的回答内容 / 知识库检索结果（那些不该进长期记忆）
        "custom_instructions": (
            "只抽取关于用户本人的稳定、可长期复用的事实（身份、角色、偏好、"
            "工作习惯、项目归属、明确让助手记住的要求）。以下内容一律不要抽取："
            "① 本次问答的过程记录（如'用户问了X，助手回答了Y'）；"
            "② 助理回答中的知识/方案/代码内容；③ 从知识库或文档检索到的内容"
            "（它们已在知识库中，不应重复记忆）；④ 寒暄、感谢、纯计算等一次性对话。"
            "没有值得抽取的内容时输出空列表。抽取条目应为简短的第三人称陈述句（不超过 60 字）。"
        ),
        "version": "v1.1",
    }


_mem: Memory | None = None
_lock = threading.Lock()


def get_memory() -> Memory:
    global _mem
    if _mem is None:
        with _lock:
            if _mem is None:
                _mem = Memory.from_config(_build_config())
    return _mem


def reset_memory() -> None:
    """key 环境变化后重建实例（测试/运维用）。"""
    global _mem
    with _lock:
        _mem = None


def _qdrant():
    """mem0 底层的 QdrantClient（用于权重 payload 维护）。"""
    return getattr(get_memory().vector_store, "client", None)


def _collection() -> str:
    return get_memory().vector_store.collection_name


def _scroll_points(user_id: str) -> list:
    """按 user_id 过滤取出该用户全部记忆点（含 payload）。"""
    client = _qdrant()
    if client is None:
        return []
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    points, _ = client.scroll(
        collection_name=_collection(),
        scroll_filter=Filter(must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]),
        limit=1000,
        with_payload=True,
    )
    return points


def add_fact(user_id: str, text: str, metadata: dict | None = None) -> dict:
    meta = {"score": DEFAULT_SCORE, "use_count": 0, "last_used": None}
    meta.update(metadata or {})
    return get_memory().add(
        messages=[{"role": "user", "content": text}],
        user_id=user_id,
        metadata=meta,
    )


def add_conversation(user_id: str, user_msg: str, assistant_msg: str) -> dict:
    """会话写入（业内标准 mem0 用法）：user/assistant 双角色消息交给抽取器。

    infer=True（默认）→ mem0 用 LLM 做语义决策：ADD 新事实 / UPDATE 已有事实 /
    DELETE 过时事实 / NOOP 忽略——去重与过时覆盖在此完成，且抽取出的条目
    是简短事实摘要而非原始回复（配合 custom_instructions 过滤流水账）。
    """
    return get_memory().add(
        messages=[
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg[:400]},  # 只作抽取上下文，防长回答撑爆
        ],
        user_id=user_id,
        metadata={"score": DEFAULT_SCORE, "use_count": 0, "last_used": None},
    )


# ---- 写入闸门（业内标准：不是每轮都值得写，先廉价过滤再交给 LLM 语义判断）----

_GREETING_RE = re.compile(
    r"^(你好|您好|hi|hello|hey|哈喽|嗨|在吗|谢谢|多谢|thanks|thank you|"
    r"再见|拜拜|bye|好的|ok|okay|嗯|哦|收到|辛苦了)[!！。.~～\s]*$",
    re.IGNORECASE,
)
_FORCE_RE = re.compile(r"(记住|记下来|帮我记|以后请记|remember)", re.IGNORECASE)
# 非稳定事实的廉价规则（零成本挡掉明显的假设/玩笑/角色扮演/测试/不确定表述）
_NON_FACT_RE = re.compile(
    r"(假如|假设|要是|如果我是|设想一下|举个例子|打个比方|比如我|"
    r"开玩笑|逗你|闹着玩|别当真|随便说说|测试一下|做个测试|测试记忆|"
    r"角色扮演|我们来演|假设你是|只是演示|示例代码|demo|样例|"
    r"我不确定|我可能|大概吧|也许|记不清了|不是真的|纯属虚构)",
    re.IGNORECASE,
)


def is_fact_like(user_msg: str) -> bool:
    """廉价规则：排除明显的假设/玩笑/角色扮演/测试/不确定表述（零成本）。"""
    return not _NON_FACT_RE.search(user_msg or "")


def is_worth_memorizing(user_msg: str, assistant_msg: str) -> bool:
    """廉价启发式闸门：过滤明显不值得写入的轮次。

    业内权衡（LangMem/Letta 的 hot path vs background 思路）：
    - 显式要求（"记住X"）→ 强制写入；
    - 寒暄/超短消息/超短回答/纯代码回答 → 跳过（省一次 LLM 抽取调用的成本与延迟）；
    - 其余交给 mem0 的抽取 LLM 做语义决策（NOOP），两层闸门配合。
    """
    u = (user_msg or "").strip()
    a = (assistant_msg or "").strip()
    if not is_fact_like(u):
        return False  # 非稳定事实表述即使含"记住"也不放行
    if _FORCE_RE.search(u):
        return True
    if len(u) < 6 or _GREETING_RE.match(u):
        return False
    if len(a) < 40:
        return False
    # 纯代码回答（代码块占比过高）不进长期记忆——代码在会话历史里就有
    if "```" in a:
        code_len = sum(len(seg) for seg in a.split("```")[1::2])
        if code_len > len(a) * 0.6:
            return False
    return True


def _owned(results, user_id: str) -> list[dict]:
    """应用侧硬隔离：mem0 2.x local(Qdrant) 的 filters 不保证生效，
    这里按每条结果自带的 user_id 二次过滤，杜绝跨租户串数据。"""
    if not isinstance(results, list):
        return []
    return [
        r for r in results
        if isinstance(r, dict)
        and (r.get("memory") or r.get("data"))
        and r.get("user_id") == user_id
    ]


# ---- 强化（reinforcement）：记忆被用到 → 权重提升 ----

def reinforce(user_id: str, point_ids: list) -> None:
    """检索命中的记忆：score+BOOST、use_count+1、last_used 刷新（best-effort）。"""
    client = _qdrant()
    if not client or not point_ids:
        return
    now = time.time()
    try:
        points = client.retrieve(
            collection_name=_collection(), ids=point_ids, with_payload=True
        )
        for p in points:
            pl = p.payload or {}
            score = float(pl.get("score", DEFAULT_SCORE))
            use_count = int(pl.get("use_count", 0))
            client.set_payload(
                collection_name=_collection(),
                payload={
                    "score": min(SCORE_CAP, score + BOOST_PER_USE),
                    "use_count": use_count + 1,
                    "last_used": now,
                },
                points=[p.id],  # qdrant-client 1.20 参数名为 points
            )
    except Exception:
        pass  # 权重维护失败不影响主流程


# ---- 遗忘（decay + forget）：长期不用的记忆权重衰减，低于阈值删除 ----

def _parse_ts(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:  # mem0 写入的是 ISO 8601 字符串
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def decay_and_forget(user_id: str | None = None) -> dict:
    """衰减权重并遗忘：score' = score * 0.5^(闲置天数/14)。

    - last_used 为准（从未用过则用 created_at）。
    - 普通记忆 score' < FORGET_THRESHOLD → 删除。
    - 种子记忆（metadata.seed）有 SEED_FLOOR 地板，不会被删除。
    user_id 传 None 时对所有内置账号执行（后台任务）。
    返回 {user: {decayed, forgotten}}。
    """
    client = _qdrant()
    if client is None:
        return {}
    targets = [user_id] if user_id else list(_SEED_MEMORIES.keys())
    stats: dict[str, dict] = {}
    now = time.time()
    for uid in targets:
        points = _scroll_points(uid)
        decayed = forgotten = 0
        to_delete: list = []
        for p in points:
            pl = p.payload or {}
            score = float(pl.get("score", DEFAULT_SCORE))
            seed = bool(pl.get("seed"))
            last = _parse_ts(pl.get("last_used")) or _parse_ts(pl.get("created_at")) or now
            days_idle = max(0.0, (now - last) / 86400.0)
            new_score = score * (0.5 ** (days_idle / HALF_LIFE_DAYS))
            if seed:
                new_score = max(new_score, SEED_FLOOR)
            if new_score < FORGET_THRESHOLD and not seed:
                to_delete.append(p.id)
                forgotten += 1
            elif abs(new_score - score) > 1e-4:
                client.set_payload(
                    collection_name=_collection(),
                    payload={"score": round(new_score, 4)},
                    points=[p.id],  # qdrant-client 1.20 参数名为 points
                )
                decayed += 1
        if to_delete:
            try:
                client.delete(collection_name=_collection(), points_selector=to_delete)
            except Exception:
                forgotten = 0
        # 容量控制：超出总量上限时按权重淘汰最低分记忆
        try:
            pruned = prune_over_cap(uid)
        except Exception:
            pruned = 0
        stats[uid] = {"decayed": decayed, "forgotten": forgotten, "pruned": pruned}
    return stats


# ---- 容量控制：单用户记忆总量上限（业内标准：超出按权重淘汰）----

def prune_over_cap(user_id: str) -> int:
    """超过 MAX_MEMORIES_PER_USER 时，删除权重最低的非种子记忆。返回删除条数。"""
    points = _scroll_points(user_id)
    if len(points) <= MAX_MEMORIES_PER_USER:
        return 0
    ranked = sorted(
        points,
        key=lambda p: (bool((p.payload or {}).get("seed")), float((p.payload or {}).get("score", DEFAULT_SCORE))),
    )  # 非种子在前、权重低的在前
    to_delete = [p.id for p in ranked[: len(points) - MAX_MEMORIES_PER_USER]]
    client = _qdrant()
    if not client or not to_delete:
        return 0
    try:
        client.delete(collection_name=_collection(), points_selector=to_delete)
        return len(to_delete)
    except Exception:
        return 0


# ---- 检索 / 列出（带强化副作用）----

def search_facts(user_id: str, query: str, top_k: int = 5) -> list[str]:
    """检索并注入长期记忆：过滤 superseded/低置信度，按 相关度×置信度×权重×时效 重排。
    只有最终入选的条目才强化（避免误记因反复被检索而越滚越牢）。"""
    result = get_memory().search(query, filters={"user_id": user_id}, top_k=top_k * 6)
    results = result.get("results", []) if isinstance(result, dict) else result
    owned = _owned(results, user_id)
    # 读取治理元数据（superseded / confidence / score / last_used）
    by_id: dict[str, dict] = {}
    try:
        by_id = {str(p.id): (p.payload or {}) for p in _scroll_points(user_id)}
    except Exception:
        pass
    now = time.time()
    ranked = []
    for r in owned:
        pl = by_id.get(str(r.get("id")), {})
        if pl.get("superseded"):
            continue  # 已被澄清取代的旧事实，不再注入
        conf = float(pl["confidence"]) if pl.get("confidence") is not None else 1.0
        if conf < MIN_INJECT_CONFIDENCE:
            continue  # 低置信度不注入
        score = float(pl.get("score", DEFAULT_SCORE))
        last = _parse_ts(pl.get("last_used")) or _parse_ts(pl.get("created_at")) or now
        freshness = 0.5 ** (max(0.0, (now - last) / 86400.0) / HALF_LIFE_DAYS)
        ranked.append((score * conf * (0.5 + 0.5 * freshness), r))
    ranked.sort(key=lambda x: -x[0])
    chosen = [r for _, r in ranked[:top_k]]
    # 业内标准：检索命中 = 记忆被使用 → 强化权重（仅对最终入选条目）
    try:
        reinforce(user_id, [r["id"] for r in chosen if r.get("id")])
    except Exception:
        pass
    # 注入截断：单条超长记忆截断，控制注入块的上下文体积
    return [
        (r.get("memory") or r.get("data") or "")[:MEM_INJECT_MAX_CHARS]
        for r in chosen
    ]


def all_facts(user_id: str) -> list[str]:
    result = get_memory().get_all(filters={"user_id": user_id})
    results = result.get("results", []) if isinstance(result, dict) else result
    return [r.get("memory") or r.get("data") for r in _owned(results, user_id)]


def all_facts_detail(user_id: str) -> list[dict]:
    """调试用：带权重详情的记忆列表（按 score 降序）。"""
    points = _scroll_points(user_id)
    out = []
    for p in points:
        pl = p.payload or {}
        last_used = _parse_ts(pl.get("last_used"))
        created = _parse_ts(pl.get("created_at"))
        out.append({
            "memory": pl.get("data") or pl.get("memory") or "",
            "score": round(float(pl.get("score", DEFAULT_SCORE)), 3),
            "use_count": int(pl.get("use_count", 0)),
            "last_used": last_used,
            "created_at": created,
            "seed": bool(pl.get("seed")),
            "confidence": (round(float(pl["confidence"]), 3) if pl.get("confidence") is not None else None),
            "category": pl.get("category"),
            "superseded": bool(pl.get("superseded")),
            "id": str(p.id),
        })
    out.sort(key=lambda x: (x["superseded"], -x["score"]))
    return out


def delete_fact(user_id: str, point_id: str) -> bool:
    """删除指定记忆点（严格校验归属，杜绝跨用户删除）。返回是否删除成功。"""
    client = _qdrant()
    if client is None or not point_id:
        return False
    target = next((p for p in _scroll_points(user_id) if str(p.id) == str(point_id)), None)
    if target is None:
        return False
    try:
        client.delete(collection_name=_collection(), points_selector=[target.id])
        return True
    except Exception:
        return False


# ---- 准入与冲突治理（写前判事实性/置信度，矛盾先澄清，旧事实标 superseded 留审计）----

_JUDGE_PROMPT = """你是长期记忆的准入与冲突裁决器。判断本轮用户消息是否包含值得长期保存的、关于用户本人的稳定事实，并与已有记忆比对冲突。

准入标准（只收稳定事实）：
- 可收：第一人称明确自述的身份/角色/城市/偏好/工作习惯/长期约束，或明确要求助手记住的事实。
- 不收：玩笑、反讽、假设（如"假如/如果我是"）、角色扮演、引用他人或测试话术、临时任务、问答过程、助理回答里的知识、情绪化一次性表达、不确定表述（"可能/大概/记不清"）。

冲突裁决（关键，务必仔细逐条比对）：
- 只要新事实与某条已有记忆**不可能同时为真**，就判定 conflict=true 并列出对应条目 id。
- 冲突包括同一属性的不同取值：姓名/身份、居住城市、职业、年龄、偏好、工作习惯、长期约束等。
- 中英文表述指向同一属性也必须识别为冲突，例如已有 "User's name is Alice" 而用户说"我叫王小明"，或已有 "Alice 位于北京" 而用户说"我住在杭州"——这两组都是冲突。
- correction=true 仅当用户明确纠正旧事实（"不是…是…""我之前说错了""其实我是…""改成…""我搬了/改名了"）；若只是平静陈述新值、未明确纠正，correction=false —— 此时应先向用户澄清，不要默默覆盖。

已有记忆（id | 内容）：
{existing}

用户消息：
{user_msg}

只输出 JSON，不要多余文字：
{{"eligible": true/false, "confidence": 0.0-1.0, "category": "identity|preference|constraint|other", "conflict": true/false, "conflict_ids": ["id1"], "correction": true/false, "reason": "<30字内理由>"}}
"""

_pending: dict[str, list[dict]] = {}
_pending_lock = threading.Lock()


def set_pending(user_id: str, info: dict) -> None:
    """登记一条待澄清冲突（内存态，与会话同生命周期）。"""
    with _pending_lock:
        lst = [x for x in _pending.get(user_id, []) if x.get("new_fact") != info.get("new_fact")]
        lst.append({**info, "ts": time.time()})
        _pending[user_id] = lst[-3:]


def get_pending(user_id: str) -> list[dict]:
    now = time.time()
    with _pending_lock:
        lst = [x for x in _pending.get(user_id, []) if now - x.get("ts", 0) < PENDING_TTL]
        _pending[user_id] = lst
        return list(lst)


def clear_pending(user_id: str) -> None:
    with _pending_lock:
        _pending.pop(user_id, None)


def pending_clarification(user_id: str) -> str | None:
    """生成注入下一轮 system prompt 的澄清提示（不污染记忆条目与计数）。"""
    items = get_pending(user_id)
    if not items:
        return None
    lines = [
        f"- 用户此前说「{str(it.get('old_fact', ''))[:80]}」，刚才又说「{str(it.get('new_fact', ''))[:80]}」"
        for it in items
    ]
    return ("【待确认的记忆冲突】\n" + "\n".join(lines) +
            "\n请先用一句话向用户确认是否要更新这条信息；确认前不要假定旧值或新值正确，也不要把未确认的内容当作已知事实。")


async def judge_candidate(user_id: str, user_msg: str) -> dict:
    """一次轻量 LLM 调用做事实性/置信度准入 + 冲突裁决。
    fail-closed：模型不可用时拒绝写入（宁可漏记，不可乱记）。"""
    fallback = {
        "eligible": False, "confidence": 0.0, "category": "other",
        "conflict": False, "conflict_ids": [], "correction": False, "reason": "裁决不可用",
    }
    try:
        existing = all_facts_detail(user_id)[:MAX_JUDGE_CANDIDATES]
    except Exception:
        existing = []
    existing_txt = "\n".join(
        f"{x['id']} | {x['memory'][:80]}" for x in existing if not x["superseded"]
    ) or "（暂无）"
    prompt = _JUDGE_PROMPT.format(existing=existing_txt, user_msg=(user_msg or "")[:600])
    try:
        from gateway import chat_once
        msg = await chat_once("deepseek", [{"role": "system", "content": prompt}], temperature=0.0, timeout=20)
        m = re.search(r"\{.*\}", msg.get("content", "") or "", re.DOTALL)
        if not m:
            return fallback
        d = json.loads(m.group(0))
        eligible = bool(d.get("eligible"))
        conf = max(0.0, min(1.0, float(d.get("confidence", 0.0))))
        if eligible and conf < MIN_FACT_CONFIDENCE:
            eligible = False
        valid_ids = {x["id"] for x in existing}
        ids = [str(i) for i in (d.get("conflict_ids") or []) if str(i) in valid_ids]
        return {
            "eligible": eligible,
            "confidence": round(conf, 3),
            "category": str(d.get("category", "other"))[:20],
            "conflict": bool(d.get("conflict")) and bool(ids),
            "conflict_ids": ids,
            "correction": bool(d.get("correction")),
            "reason": str(d.get("reason", ""))[:60],
        }
    except Exception as e:
        log.warning("记忆准入裁决失败（fail-closed，跳过写入）: %s", e)
        return fallback


def snapshot_ids(user_id: str) -> set[str]:
    """写入前记录已有记忆点 id 集合，用于定位本轮新增条目。"""
    try:
        return {str(p.id) for p in _scroll_points(user_id)}
    except Exception:
        return set()


def stamp_new_facts(user_id: str, before: set[str], confidence: float, category: str) -> int:
    """给本轮新写入的记忆点补写治理元数据（置信度/类别/来源）。"""
    client = _qdrant()
    if client is None:
        return 0
    try:
        new_ids = [p.id for p in _scroll_points(user_id) if str(p.id) not in before]
        if not new_ids:
            return 0
        client.set_payload(
            collection_name=_collection(),
            payload={
                "confidence": round(confidence, 3),
                "category": category,
                "source": "conversation",
                "superseded": False,
            },
            points=new_ids,
        )
        return len(new_ids)
    except Exception:
        return 0


def mark_superseded(user_id: str, point_ids: list[str]) -> int:
    """冲突澄清后把旧事实标为 superseded（留审计轨迹，不再参与检索/注入）。"""
    client = _qdrant()
    if client is None or not point_ids:
        return 0
    try:
        owned = {str(p.id): p.id for p in _scroll_points(user_id)}
        ids = [owned[i] for i in point_ids if i in owned]
        if not ids:
            return 0
        client.set_payload(
            collection_name=_collection(),
            payload={"superseded": True, "superseded_at": time.time()},
            points=ids,
        )
        return len(ids)
    except Exception:
        return 0


# ---- 初始化：按账号播种种子记忆 ----

def seed_user(user_id: str) -> int:
    """账号无任何记忆时播种画像种子（infer=False 直存，不走 LLM 抽取）。返回播种条数。"""
    try:
        existing = all_facts(user_id)
    except Exception:
        existing = []
    if existing:
        return 0  # 已有记忆不覆盖
    n = 0
    for text in _SEED_MEMORIES.get(user_id, []):
        try:
            get_memory().add(
                messages=[{"role": "user", "content": text}],
                user_id=user_id,
                metadata={"score": SEED_SCORE, "use_count": 0, "last_used": None, "seed": True},
                infer=False,  # 直存原文，不经过 LLM 抽取（快且确定）
            )
            n += 1
        except Exception:
            continue
    return n


def seed_all() -> dict[str, int]:
    """为所有内置账号播种；返回 {user: 播种条数}（0 = 已有记忆，跳过）。"""
    return {uid: seed_user(uid) for uid in _SEED_MEMORIES}
