"""RAG 知识库：文档切分 + 智谱 embedding-3 向量化 + Qdrant 本地持久化。

- 每个用户一个 collection（rag_u_<hash>），天然多租户隔离。
- ingest：文本按字符窗口切分 → 批量 embedding → upsert。
- search：query embedding → query_points → 返回带 score 的片段。
- API Key 从环境变量读取，不落盘；数据存 backend/.rag_data。
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
import uuid
from pathlib import Path

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams, Filter, FieldCondition, MatchValue, ScrollRequest

_DATA_DIR = Path(__file__).parent / ".rag_data"
if not _DATA_DIR.exists():
    _DATA_DIR.mkdir()

_ZHIPU_EMBED_URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"
_DIM = 2048
_client: QdrantClient | None = None
_lock = threading.Lock()


def _key() -> str:
    return os.environ.get("ZAPIKEY") or os.environ.get("ZHIPU_API_KEY") or ""


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        with _lock:
            if _client is None:
                _client = QdrantClient(path=str(_DATA_DIR))
    return _client


def _collection(user_id: str) -> str:
    h = hashlib.md5(user_id.encode()).hexdigest()[:12]
    return f"rag_u_{h}"


def _ensure_collection(user_id: str):
    c = get_client()
    name = _collection(user_id)
    if not c.collection_exists(name):
        c.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=_DIM, distance=Distance.COSINE),
        )


def embed(texts: list[str]) -> list[list[float]]:
    """调用智谱 embedding-3，返回向量列表。"""
    if not _key():
        raise RuntimeError("ZAPIKEY 未配置，无法生成向量")
    with httpx.Client(timeout=60) as client:
        resp = client.post(
            _ZHIPU_EMBED_URL,
            headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"},
            json={"model": "embedding-3", "input": texts},
        )
    if resp.status_code != 200:
        raise RuntimeError(f"embedding HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json().get("data", [])
    # 智谱返回可能按 index 顺序，显式排序
    vectors = [(d.get("index", 0), d["embedding"]) for d in data]
    vectors.sort(key=lambda x: x[0])
    return [v for _, v in vectors]


def chunk_text(text: str, size: int = 500, overlap: int = 80) -> list[str]:
    """按字符窗口切分，尽量在句末断开。"""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # 在窗口内找最后一个句号/分号作为断点
            cut = max(text.rfind("。", start, end), text.rfind("；", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def ingest(user_id: str, text: str, title: str = "") -> dict:
    """入库：切分 → 向量化 → upsert。返回入库片段数。"""
    chunks = chunk_text(text)
    if not chunks:
        return {"ok": False, "error": "空文档", "chunks": 0}
    _ensure_collection(user_id)
    vectors = embed(chunks)
    c = get_client()
    name = _collection(user_id)
    points = [
        PointStruct(
            id=uuid.uuid4().hex,
            vector=vec,
            payload={"user_id": user_id, "title": title, "text": ch, "chunk": i},
        )
        for i, (ch, vec) in enumerate(zip(chunks, vectors))
    ]
    c.upsert(collection_name=name, points=points)
    return {"ok": True, "chunks": len(chunks), "title": title, "collection": name}


def search(user_id: str, query: str, top_k: int = 4) -> list[dict]:
    """语义检索，返回 [{text, title, score}]。应用侧按 user_id 二次过滤兜底。"""
    _ensure_collection(user_id)
    name = _collection(user_id)
    vec = embed([query])[0]
    c = get_client()
    resp = c.query_points(
        collection_name=name,
        query=vec,
        limit=top_k * 2,
        with_payload=True,
    )
    out = []
    for p in resp.points:
        payload = p.payload or {}
        # 应用侧硬隔离：collection 已按用户分，这里再校验 payload
        if payload.get("user_id") != user_id:
            continue
        out.append({
            "text": payload.get("text", ""),
            "title": payload.get("title", ""),
            "score": round(p.score, 4),
        })
        if len(out) >= top_k:
            break
    return out


def stats(user_id: str) -> dict:
    """返回用户知识库统计。"""
    name = _collection(user_id)
    c = get_client()
    if not c.collection_exists(name):
        return {"user_id": user_id, "count": 0, "collection": name}
    info = c.get_collection(name)
    return {"user_id": user_id, "count": info.points_count, "collection": name}


def list_titles(user_id: str) -> dict:
    """知识库文档清单（标题 → 片段数）。

    业内标准做法（Anthropic/OpenAI RAG 指南）：把知识库内容清单注入 system prompt，
    模型"看得见"库里有什么，才会对相关问题主动发起检索——
    否则工具描述再好，模型对常识类问题也倾向于直接回答而不调用检索。
    """
    name = _collection(user_id)
    c = get_client()
    if not c.collection_exists(name):
        return {"count": 0, "titles": {}}
    points, _ = c.scroll(collection_name=name, limit=1000, with_payload=True)
    titles: dict[str, int] = {}
    for p in points:
        pl = p.payload or {}
        if pl.get("user_id") != user_id:
            continue
        t = pl.get("title") or "未命名文档"
        titles[t] = titles.get(t, 0) + 1
    return {"count": sum(titles.values()), "titles": titles}


# ---- 演示文档：知识库为空时播种，让 RAG 触发链路开箱可测 ----
_DEMO_DOCS: list[tuple[str, str]] = [
    (
        "比亚迪汽车产品线速览",
        "比亚迪乘用车产品体系分为四大板块。一、王朝网：秦（秦PLUS、秦L，紧凑级轿车）、"
        "汉（中大型轿车，含DM-i插混与EV纯电）、唐（中型SUV）、宋（宋Pro、宋L、宋PLUS，紧凑级SUV）、"
        "元（元UP、元PLUS，小型纯电SUV）。二、海洋网：海豚（小型纯电车）、海豹（中型纯电轿车，"
        "含海豹06、海豹07）、海狮（海狮05、海狮07纯电SUV）、驱逐舰05（紧凑级插混轿车）。"
        "三、高端品牌：腾势（D9 MPV、N7、N8、Z9）、方程豹（豹5、豹8硬派越野）、仰望（U8豪华越野、U9超跑）。"
        "四、动力技术线：DM-i主打经济性插混、DM-p主打性能、EV纯电（e平台3.0），"
        "2024年起部分车型搭载第五代DM技术，百公里亏电油耗低至2.9L。",
    ),
]


def seed_demo_docs(user_id: str) -> int:
    """知识库为空时播种演示文档（不覆盖已有文档）。返回入库文档数。"""
    try:
        if stats(user_id).get("count", 0) > 0:
            return 0
        n = 0
        for title, text in _DEMO_DOCS:
            try:
                ingest(user_id, text, title)
                n += 1
            except Exception:
                continue
        return n
    except Exception:
        return 0


def rag_search_tool_def() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": (
                "从用户的私有知识库中检索相关文档片段。"
                "系统提示中若列出了用户知识库的文档清单，凡问题与清单主题相关"
                "（即使看起来像普通常识问题），都必须先调用本工具检索、基于检索结果回答，"
                "不要仅凭自身知识直接作答。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                },
                "required": ["query"],
            },
        },
    }
