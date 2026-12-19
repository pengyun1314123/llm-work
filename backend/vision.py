"""多模态：图片理解（智谱 glm-4v-flash，OpenAI 兼容 content 数组格式）。

- 输入：base64 图片（data URL 或纯 base64）+ 文本问题。
- 输出：模型对图片的回答。
- 所有 key 从环境变量读取，不落盘。
"""
from __future__ import annotations

import os
from collections.abc import AsyncIterator

import httpx

_MODEL = "glm-4v-flash"
_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"


def _key() -> str:
    return os.environ.get("ZAPIKEY") or os.environ.get("ZHIPU_API_KEY") or ""


def _to_data_url(image: str) -> str:
    if image.startswith("data:"):
        return image
    # 猜测 MIME（PNG/JPEG 常见魔数）
    return "data:image/jpeg;base64," + image


async def describe(image: str, question: str = "描述这张图片", timeout: float = 60.0) -> str:
    """非流式图片理解，返回文本回答。"""
    if not _key():
        raise RuntimeError("ZAPIKEY 未配置，无法使用图片理解")
    content = [
        {"type": "image_url", "image_url": {"url": _to_data_url(image)}},
        {"type": "text", "text": question},
    ]
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(
            _URL,
            headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"},
            json={"model": _MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 500},
        )
    if resp.status_code != 200:
        raise RuntimeError(f"视觉模型 HTTP {resp.status_code}: {resp.text[:200]}")
    return resp.json()["choices"][0]["message"].get("content", "")


async def describe_stream(image: str, question: str = "描述这张图片", timeout: float = 60.0) -> AsyncIterator[str]:
    """流式图片理解，逐段 yield 文本。"""
    if not _key():
        raise RuntimeError("ZAPIKEY 未配置")
    content = [
        {"type": "image_url", "image_url": {"url": _to_data_url(image)}},
        {"type": "text", "text": question},
    ]
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", _URL,
            headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"},
            json={"model": _MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 500, "stream": True},
        ) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                raise RuntimeError(f"视觉模型 HTTP {resp.status_code}: {body.decode(errors='ignore')[:200]}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                import json
                try:
                    chunk = json.loads(data)
                except Exception:
                    continue
                delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                if delta:
                    yield delta
