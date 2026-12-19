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

import os
import threading
import time
from datetime import datetime
from pathlib import Path

from mem0 import Memory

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
        stats[uid] = {"decayed": decayed, "forgotten": forgotten}
    return stats


# ---- 检索 / 列出（带强化副作用）----

def search_facts(user_id: str, query: str, top_k: int = 5) -> list[str]:
    result = get_memory().search(query, filters={"user_id": user_id}, top_k=top_k * 3)
    results = result.get("results", []) if isinstance(result, dict) else result
    owned = _owned(results, user_id)[:top_k]
    # 业内标准：检索命中 = 记忆被使用 → 强化权重
    try:
        ids = [r["id"] for r in owned if r.get("id")]
        reinforce(user_id, ids)
    except Exception:
        pass
    return [r.get("memory") or r.get("data") for r in owned]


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
            "id": str(p.id),
        })
    out.sort(key=lambda x: -x["score"])
    return out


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
