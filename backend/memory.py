"""长期记忆层：基于 mem0 + 本地 Qdrant，LLM 抽取用 DeepSeek，embedding 用智谱。

- 跨会话记住用户偏好/事实，按 user_id 隔离（多租户基础）。
- 所有 key 从环境变量读取，不落盘。
- 向量库用 Qdrant local 模式（嵌入式，无需外部服务），数据存 backend/.mem0_data。
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from mem0 import Memory

_DATA_DIR = Path(__file__).parent / ".mem0_data"
if not _DATA_DIR.exists():
    _DATA_DIR.mkdir()


def _key(name: str, alt: str | None = None) -> str:
    return os.environ.get(name) or os.environ.get(alt or "", "") or ""


_config = {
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
            "api_key": _key("ZAPIKEY", "ZHIPU_API_KEY"),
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
                _mem = Memory.from_config(_config)
    return _mem


def add_fact(user_id: str, text: str, metadata: dict | None = None) -> dict:
    return get_memory().add(
        messages=[{"role": "user", "content": text}],
        user_id=user_id,
        metadata=metadata or {},
    )


def _owned(results, user_id: str) -> list[dict]:
    """应用侧硬隔离：mem0 2.x local(Qdrant) 的 filters 不保证生效，
    这里按每条结果自带的 user_id 二次过滤，杜绝跨租户串数据。"""
    if not isinstance(results, list):
        return []
    return [
        r for r in results
        if isinstance(r, dict)
        and r.get("memory")
        and r.get("user_id") == user_id
    ]


def search_facts(user_id: str, query: str, top_k: int = 5) -> list[str]:
    result = get_memory().search(query, filters={"user_id": user_id}, top_k=top_k * 3)
    results = result.get("results", []) if isinstance(result, dict) else result
    return [r["memory"] for r in _owned(results, user_id)[:top_k]]


def all_facts(user_id: str) -> list[str]:
    result = get_memory().get_all(filters={"user_id": user_id})
    results = result.get("results", []) if isinstance(result, dict) else result
    return [r["memory"] for r in _owned(results, user_id)]
