"""模型网关：统一 OpenAI 兼容接口，覆盖 DeepSeek / 智谱，支持流式与故障转移。

所有模型调用都走这里，避免框架层绑定厂商；网关层负责 key 注入、端点差异、
重试与降级。未引入 litellm，减少依赖，端点差异用少量代码吸收。
"""
from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator

import httpx

from config import PROVIDERS, ModelProvider
from logging_setup import get_logger

log = get_logger(__name__)  # gateway


class GatewayError(Exception):
    pass


def provider_ready(p: ModelProvider) -> bool:
    return bool(p.api_key())


async def chat_stream(
    provider_name: str,
    messages: list[dict],
    model: str | None = None,
    tools: list[dict] | None = None,
    temperature: float = 0.7,
    timeout: float = 60.0,
) -> AsyncIterator[dict]:
    """流式调用模型。

    yield 规范化后的增量块：
      {"kind": "text", "delta": "..."}
      {"kind": "tool_call_start", "index": 0, "id": "...", "name": "..."}
      {"kind": "tool_call_args", "index": 0, "delta": "..."}
      {"kind": "finish", "reason": "stop|tool_calls"}
    """
    p = PROVIDERS.get(provider_name)
    if not p:
        raise GatewayError(f"未知 provider: {provider_name}")
    if not provider_ready(p):
        raise GatewayError(f"{provider_name} 的 API Key 未配置（环境变量 {p.api_key_env}）")

    use_model = model or p.default_model
    payload: dict = {
        "model": use_model,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    url = f"{p.base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {p.api_key()}",
        "Content-Type": "application/json",
    }

    _t0 = time.perf_counter()
    out_chars = 0
    usage: dict = {}
    finish_reason = None
    log.info("LLM 流式调用开始 provider=%s model=%s messages=%d tools=%d", provider_name, use_model, len(messages), len(tools or []))
    log.debug("LLM 流式请求 payload provider=%s model=%s 首条消息=%.120s", provider_name, use_model, str(messages)[:120])
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                log.error("LLM 流式调用失败 provider=%s model=%s HTTP=%d body=%.300s", provider_name, use_model, resp.status_code, body.decode(errors="ignore"))
                raise GatewayError(f"{provider_name} HTTP {resp.status_code}: {body.decode(errors='ignore')[:300]}")
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                # 末尾 usage 块（choices 为空、带 usage）—— token 统计
                usage = chunk.get("usage")
                if usage and not chunk.get("choices"):
                    yield {"kind": "usage", "usage": usage}
                    continue

                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason")

                if delta.get("content"):
                    out_chars += len(delta["content"])
                    yield {"kind": "text", "delta": delta["content"]}

                # 推理模型的思维链（deepseek-reasoner）
                if delta.get("reasoning_content"):
                    yield {"kind": "reasoning", "delta": delta["reasoning_content"]}

                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    fn = tc.get("function") or {}
                    if tc.get("id"):
                        log.debug("LLM 工具调用开始 provider=%s model=%s tool=%s", provider_name, use_model, fn.get("name", ""))
                        yield {"kind": "tool_call_start", "index": idx, "id": tc["id"], "name": fn.get("name", "")}
                    if fn.get("arguments"):
                        yield {"kind": "tool_call_args", "index": idx, "delta": fn["arguments"]}

                if finish:
                    finish_reason = finish
                    yield {"kind": "finish", "reason": finish}

    dur = time.perf_counter() - _t0
    log.info(
        "LLM 流式调用完成 provider=%s model=%s 输出字符=%d finish=%s tokens(入/出)=%s/%s 耗时=%.1fs",
        provider_name, use_model, out_chars, finish_reason,
        usage.get("prompt_tokens", "?") if usage else "?",
        usage.get("completion_tokens", "?") if usage else "?",
        dur,
    )


async def chat_once(
    provider_name: str,
    messages: list[dict],
    model: str | None = None,
    tools: list[dict] | None = None,
    temperature: float = 0.3,
    timeout: float = 30.0,
) -> dict:
    """非流式调用，返回完整 message 对象（用于意图分类等轻量任务）。"""
    p = PROVIDERS.get(provider_name)
    if not p or not provider_ready(p):
        raise GatewayError(f"{provider_name} 不可用")
    payload = {
        "model": model or p.default_model,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    _t0 = time.perf_counter()
    log.info("LLM 非流式调用 provider=%s model=%s messages=%d tools=%d", provider_name, model or p.default_model, len(messages), len(tools or []))
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(
            f"{p.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {p.api_key()}", "Content-Type": "application/json"},
            json=payload,
        )
        if resp.status_code != 200:
            log.error("LLM 非流式调用失败 provider=%s model=%s HTTP=%d body=%.300s", provider_name, model or p.default_model, resp.status_code, resp.text[:300])
            raise GatewayError(f"{provider_name} HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        msg = (data.get("choices") or [{}])[0].get("message", {})
        usage = data.get("usage") or {}
        log.info(
            "LLM 非流式调用完成 provider=%s model=%s tokens(入/出)=%s/%s 耗时=%.1fs",
            provider_name, model or p.default_model,
            usage.get("prompt_tokens", "?"), usage.get("completion_tokens", "?"),
            time.perf_counter() - _t0,
        )
        return msg


def tools_to_openai(tool_specs: list[dict]) -> list[dict]:
    """把内部工具定义转成 OpenAI tools 格式。"""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in tool_specs
    ]
