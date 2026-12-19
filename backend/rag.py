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


def rag_search_tool_def() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "从用户的私有知识库中检索相关文档片段。当用户问到文档、资料、知识库内容时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                },
                "required": ["query"],
            },
        },
    }
