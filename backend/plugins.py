"""插件市场：声明式 manifest 扫描、注册、启用/禁用。

- 插件以 plugins/*.json 定义（id/name/description/prompt_addon/tools/enabled_by_default）。
- 启用状态按用户持久化到 .traces/plugins_state.json。
- 已启用插件的 prompt_addon 会注入到 Agent 的 system prompt（轻量插件模型）。
- 生产可换成真正的插件包（含可执行工具/沙箱），接口保持兼容。
"""
from __future__ import annotations

import json
from pathlib import Path

_PLUGINS_DIR = Path(__file__).parent / "plugins"
_STATE_FILE = Path(__file__).parent / ".traces" / "plugins_state.json"


def _load_manifests() -> dict[str, dict]:
    manifests: dict[str, dict] = {}
    if not _PLUGINS_DIR.exists():
        return manifests
    for f in _PLUGINS_DIR.glob("*.json"):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
            if m.get("id"):
                m.setdefault("tools", [])
                m.setdefault("prompt_addon", "")
                m.setdefault("enabled_by_default", False)
                manifests[m["id"]] = m
        except Exception:
            continue
    return manifests


def _load_state() -> dict[str, dict[str, bool]]:
    if _STATE_FILE.exists():
        try:
            return json.loads(_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_state(state: dict):
    if not _STATE_FILE.parent.exists():
        _STATE_FILE.parent.mkdir()
    _STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def catalog(user_id: str = "anonymous") -> list[dict]:
    """插件市场列表：manifest + 当前用户启用状态。"""
    manifests = _load_manifests()
    state = _load_state().get(user_id, {})
    out = []
    for pid, m in manifests.items():
        enabled = state.get(pid, m["enabled_by_default"])
        out.append({
            "id": pid, "name": m["name"], "version": m.get("version", "1.0"),
            "description": m.get("description", ""), "author": m.get("author", ""),
            "tools": m.get("tools", []), "enabled": bool(enabled),
        })
    return out


def toggle(user_id: str, plugin_id: str) -> dict | None:
    manifests = _load_manifests()
    if plugin_id not in manifests:
        return None
    state = _load_state()
    user_state = state.setdefault(user_id, {})
    current = user_state.get(plugin_id, manifests[plugin_id]["enabled_by_default"])
    user_state[plugin_id] = not current
    state[user_id] = user_state
    _save_state(state)
    return {"id": plugin_id, "enabled": not current}


def enabled_prompt_addons(user_id: str) -> list[str]:
    """返回当前用户已启用插件的 prompt 增量。"""
    manifests = _load_manifests()
    state = _load_state().get(user_id, {})
    addons = []
    for pid, m in manifests.items():
        enabled = state.get(pid, m["enabled_by_default"])
        if enabled and m.get("prompt_addon"):
            addons.append(m["prompt_addon"])
    return addons
