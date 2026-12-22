"""分层记忆（L0/L1/L2/L3）：复用现有技术栈的「经历记忆」实现，不引入外部服务。

分层对应（对齐业界 L0→L3 逐层蒸馏标准）：
- L0 原始对话：会话 messages，存 store 的 llmwork:thread:{uid}:{tid}（TTL 7 天热窗口；
  原文另有 .data/raw/raw-*.jsonl 永久归档）；
- L1 会话摘要：一段对话压缩成一条 episode，SQLite（.data/episodic.db）为事实源
  （无 TTL，不随会话/Redis 过期），Redis 仅作热缓存镜像；带 threadId / title /
  summary / createdAt / level=L1 / source；
- L2 主题聚合：同主题多条 L1 归并成一个主题块（level=L2），降低检索碎片化；
- L3 稳定画像：现有 mem0 事实画像（memory.py），本模块不触碰。

检索（混合召回 + RRF + 时效 + 预算）：
- 向量通道：复用 rag.embed（智谱 embedding-3）+ rag.get_client 的独立 collection
  （epi_u_<hash>，与 RAG 文档 collection 分区隔离，共享同一 Qdrant 实例避免单进程锁冲突）；
- 关键词通道：FTS5 trigram 中文子串匹配（SQLite episodes_fts）补候选 + 零成本
  bigram Jaccard（summary.relevance）打分，向量不可用时兜底；
- RRF 融合两路排名 → 时效衰减（半衰期）→ 相关度门槛 → tokens/条数预算截断。
- 全程 fail-soft：任何异常降级到纯关键词或空，绝不阻塞主回复。
"""
from __future__ import annotations

import hashlib
import math
import os
import time
import uuid

import rag
from logging_setup import get_logger
from store import store
from summary import relevance

log = get_logger(__name__)

# 分层标记
LEVEL_L0 = "L0"
LEVEL_L1 = "L1"
LEVEL_L2 = "L2"
LEVEL_L3 = "L3"

# 检索与预算参数（对齐三重预算约束：条目数 / 字符预算 / 相关度门槛）
MIN_VECTOR_SCORE = float(os.environ.get("EPISODE_MIN_VECTOR_SCORE", "0.30"))
MIN_KEYWORD_SCORE = float(os.environ.get("EPISODE_MIN_KEYWORD_SCORE", "0.06"))
HALF_LIFE_DAYS = float(os.environ.get("EPISODE_HALF_LIFE_DAYS", "30"))
MAX_INJECT_EPISODES = int(os.environ.get("EPISODE_MAX_INJECT", "3"))
MAX_INJECT_CHARS = int(os.environ.get("EPISODE_MAX_CHARS", "420"))
RRF_K = 60
MAX_EPISODES_PER_USER = 200   # 单用户 episode 上限，防无限膨胀
L2_MERGE_SIMILARITY = 0.18    # L1→L2 主题归并的 bigram 相似度阈值


def _collection(uid: str) -> str:
    h = hashlib.md5(uid.encode()).hexdigest()[:12]
    return f"epi_u_{h}"


def _point_id(eid: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"llmwork:episode:{eid}"))


def _ensure_collection(uid: str):
    c = rag.get_client()
    name = _collection(uid)
    if not c.collection_exists(name):
        c.create_collection(
            collection_name=name,
            vectors_config=rag.VectorParams(size=rag._DIM, distance=rag.Distance.COSINE),
        )


def _embed_one(text: str) -> list[float] | None:
    try:
        return rag.embed([text])[0]
    except Exception as e:
        log.debug("episode embedding 不可用（降级关键词通道）: %s", e)
        return None


def _upsert_vector(uid: str, ep: dict) -> None:
    text = (ep.get("summary") or "").strip()
    if not text:
        return
    vec = _embed_one(text)
    if vec is None:
        return
    try:
        _ensure_collection(uid)
        rag.get_client().upsert(
            collection_name=_collection(uid),
            points=[rag.PointStruct(
                id=_point_id(ep["id"]),
                vector=vec,
                payload={
                    "user_id": uid,
                    "episode_id": ep["id"],
                    "level": ep.get("level", LEVEL_L1),
                    "summary": text,
                    "created_at": ep.get("createdAt", time.time()),
                },
            )],
        )
    except Exception as e:
        log.debug("episode 向量写入失败（元数据仍保留）: %s", e)


def _delete_vector(uid: str, eid: str) -> None:
    try:
        c = rag.get_client()
        name = _collection(uid)
        if c.collection_exists(name):
            c.delete(collection_name=name, points_selector=[_point_id(eid)])
    except Exception as e:
        log.debug("episode 向量删除失败: %s", e)


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


def add_episode(
    uid: str,
    *,
    thread_id: str,
    title: str,
    summary: str,
    level: str = LEVEL_L1,
    source: str = "session_summary",
    member_ids: list[str] | None = None,
    created_at: float | None = None,
) -> dict:
    """写入一条 L1 会话摘要或 L2 主题块；同 threadId+level 幂等（不重复生成）。"""
    summary = (summary or "").strip()
    if not summary:
        return {}
    if level == LEVEL_L1:
        for existing in store.list_episodes(uid):
            if existing.get("threadId") == thread_id and existing.get("level") == LEVEL_L1:
                return existing
    ep = {
        "id": _new_id(),
        "userId": uid,
        "threadId": thread_id,
        "title": (title or "").strip(),
        "summary": summary,
        "level": level,
        "source": source,
        "createdAt": created_at or time.time(),
        "memberIds": member_ids or [],
    }
    store.save_episode(uid, ep["id"], ep)
    _upsert_vector(uid, ep)
    _evict_over_cap(uid)
    return ep


def _evict_over_cap(uid: str) -> None:
    """超出总量上限时淘汰最旧的 L1（L2 主题块随成员失效单独清理）。"""
    eps = store.list_episodes(uid)
    if len(eps) <= MAX_EPISODES_PER_USER:
        return
    l1 = sorted((e for e in eps if e.get("level") == LEVEL_L1), key=lambda x: x.get("createdAt", 0))
    for e in l1[:len(eps) - MAX_EPISODES_PER_USER]:
        delete_episode(uid, e["id"])


def delete_episode(uid: str, eid: str) -> bool:
    """删除一条 episode（元数据 + 向量），严格按 userId 归属校验。"""
    ep = store.get_episode(uid, eid)
    if not ep or ep.get("userId") != uid:
        return False
    ok = store.delete_episode(uid, eid)
    _delete_vector(uid, eid)
    return ok


def list_episodes(uid: str, level: str | None = None) -> list[dict]:
    eps = store.list_episodes(uid)
    return [e for e in eps if not level or e.get("level") == level]


def _vector_hits(uid: str, query: str, limit: int = 12) -> list[tuple[str, float]]:
    vec = _embed_one(query)
    if vec is None:
        return []
    try:
        c = rag.get_client()
        name = _collection(uid)
        if not c.collection_exists(name):
            return []
        resp = c.query_points(collection_name=name, query=vec, limit=limit, with_payload=True)
        out = []
        for p in resp.points:
            pl = p.payload or {}
            if pl.get("user_id") != uid:
                continue
            if p.score < MIN_VECTOR_SCORE:
                continue
            out.append((pl.get("episode_id", ""), round(p.score, 4)))
        return out
    except Exception as e:
        log.debug("episode 向量检索失败（降级关键词通道）: %s", e)
        return []


def _keyword_hits(uid: str, query: str, limit: int = 12) -> list[tuple[str, float]]:
    """关键词通道：FTS5 trigram 子串匹配（SQLite）补候选 + bigram Jaccard 打分，两者并集。"""
    scored: dict[str, float] = {}
    for ep in list_episodes(uid):
        r = relevance(query, ep.get("summary", ""))
        if r >= MIN_KEYWORD_SCORE:
            scored[ep["id"]] = r
    try:
        for ep in store.search_episodes_fts(uid, query, limit=limit):
            if ep.get("userId") != uid or ep["id"] in scored:
                continue
            r = relevance(query, ep.get("summary", ""))
            if r >= MIN_KEYWORD_SCORE:
                scored[ep["id"]] = r
    except Exception:
        pass
    out = sorted(scored.items(), key=lambda x: -x[1])
    return out[:limit]


def _rrf(rankings: list[list[tuple[str, float]]]) -> dict[str, float]:
    """Reciprocal Rank Fusion：融合多路排名，对量纲不敏感。"""
    out: dict[str, float] = {}
    for ranking in rankings:
        for rank, (eid, _) in enumerate(ranking, start=1):
            out[eid] = out.get(eid, 0.0) + 1.0 / (RRF_K + rank)
    return out


def _decay(created_at: float, now: float) -> float:
    age_days = max(0.0, (now - created_at) / 86400.0)
    return math.pow(0.5, age_days / HALF_LIFE_DAYS) if HALF_LIFE_DAYS > 0 else 1.0


def retrieve(uid: str, query: str, exclude_thread: str = "", top_k: int = MAX_INJECT_EPISODES) -> list[dict]:
    """混合召回 + RRF + 时效衰减 + 预算截断，返回可注入 system prompt 的 episode 列表。"""
    if not query or not query.strip():
        return []
    vhits = _vector_hits(uid, query)
    khits = _keyword_hits(uid, query)
    if not vhits and not khits:
        return []
    fused = _rrf([vhits, khits])
    vmap = dict(vhits)
    kmap = dict(khits)
    now = time.time()
    scored = []
    for eid, rrf_score in fused.items():
        ep = store.get_episode(uid, eid)
        if not ep:
            continue
        if exclude_thread and ep.get("threadId") == exclude_thread:
            continue
        decayed = rrf_score * _decay(ep.get("createdAt", now), now)
        scored.append({
            **ep,
            "vectorScore": vmap.get(eid),
            "keywordScore": kmap.get(eid),
            "rankScore": round(decayed, 5),
        })
    scored.sort(key=lambda x: -x["rankScore"])
    out: list[dict] = []
    chars = 0
    for ep in scored[:top_k]:
        s = ep.get("summary", "")
        if chars + len(s) > MAX_INJECT_CHARS and out:
            continue
        out.append(ep)
        chars += len(s)
    return out


def consolidate(uid: str) -> dict:
    """L1→L2 主题聚合：把相似度达标的 L1 归并为 L2 主题块（零额外 LLM 调用）。

    单遍贪心聚类：按 createdAt 降序扫描 L1，归入首个相似度达标的已有簇，否则新建簇。
    仅对含 ≥2 条 L1 的簇生成 L2；重新聚合时清理失去成员的旧 L2。
    """
    l1 = sorted(list_episodes(uid, LEVEL_L1), key=lambda x: -x.get("createdAt", 0))
    if not l1:
        return {"created": 0, "themes": 0}
    clusters: list[list[dict]] = []
    for ep in l1:
        text = ep.get("summary", "")
        placed = False
        for cl in clusters:
            if any(relevance(text, m.get("summary", "")) >= L2_MERGE_SIMILARITY for m in cl):
                cl.append(ep)
                placed = True
                break
        if not placed:
            clusters.append([ep])
    multi = [cl for cl in clusters if len(cl) >= 2]
    live_ids = {m["id"] for cl in multi for m in cl}
    # 清理成员已失效的旧 L2
    for old in list_episodes(uid, LEVEL_L2):
        if not set(old.get("memberIds", [])).issubset(live_ids):
            delete_episode(uid, old["id"])
    created = 0
    for cl in multi:
        member_ids = sorted(m["id"] for m in cl)
        # 幂等：已存在相同成员集合的 L2 则跳过
        if any(sorted(old.get("memberIds", [])) == member_ids for old in list_episodes(uid, LEVEL_L2)):
            continue
        lead = cl[0]
        theme_summary = "；".join(dict.fromkeys(m["summary"].rstrip("。.") for m in cl))[:MAX_INJECT_CHARS]
        add_episode(
            uid, thread_id="", title=lead.get("title") or "主题归纳",
            summary=theme_summary, level=LEVEL_L2, source="consolidation",
            member_ids=member_ids, created_at=time.time(),
        )
        created += 1
    return {"created": created, "themes": len(list_episodes(uid, LEVEL_L2))}


def stats(uid: str) -> dict:
    """分层记忆统计，供调试页展示。"""
    eps = list_episodes(uid)
    ready = bool(getattr(store, "sqlite_ready", False))
    return {
        "levels": {
            LEVEL_L0: "会话 messages（store.thread，TTL 7 天热窗口；原文另有 .data/raw JSONL 永久归档）",
            LEVEL_L1: "会话摘要 episode（SQLite episodic.db 事实源，无 TTL；Redis 仅热缓存）",
            LEVEL_L2: "主题聚合块（L1 归并，零额外模型调用）",
            LEVEL_L3: "事实画像（mem0 + Qdrant .mem0_data）",
        },
        "l1Count": sum(1 for e in eps if e.get("level") == LEVEL_L1),
        "l2Count": sum(1 for e in eps if e.get("level") == LEVEL_L2),
        "storage": (
            f"SQLite（backend/.data/episodic.db 事实源{'就绪' if ready else '不可用：' + getattr(store, 'db_error', '')}）"
            " + Redis 热缓存（llmwork:episode:{uid}:{eid}）"
            " + Qdrant（epi_u_<hash> 向量，复用 rag 实例）"
        ),
        "retrieval": {
            "channels": ["vector(智谱 embedding-3)", "keyword(FTS5 trigram + bigram Jaccard)"],
            "fusion": "RRF(k=60)",
            "decay": f"半衰期 {HALF_LIFE_DAYS} 天",
            "minVectorScore": MIN_VECTOR_SCORE,
            "minKeywordScore": MIN_KEYWORD_SCORE,
            "maxInject": MAX_INJECT_EPISODES,
            "maxChars": MAX_INJECT_CHARS,
        },
    }
