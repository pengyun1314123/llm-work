"""动态注册中心：自定义 Agent 与 MCP 服务的注册/更新/删除，持久化到 .traces/。

对应调研文档 P0 第 4 项"Agent 注册中心：Agent 以配置/插件形式注册，可热插拔"。

设计（业内标准做法）：
1. 自定义 Agent = A2A Agent Card 语义的字段集（名称/描述/技能/能力/默认模型），
   注册后与内置 Agent 平权：意图路由、编排、A2A 委派、卡片页全部可见。
2. MCP 服务是"能力源"而非 Agent（MCP 给 Agent 装手，A2A 给 Agent 同事）：
   单独注册 stdio/http 两种传输的服务配置，Agent 通过 mcp_servers 字段挂载。
3. 持久化到 .traces/agents.json 与 .traces/mcp_servers.json（启动时恢复）。
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path

from config import AGENTS, AgentSpec

_TRACE_DIR = Path(__file__).parent / ".traces"
AGENT_FILE = _TRACE_DIR / "agents.json"
MCP_FILE = _TRACE_DIR / "mcp_servers.json"

VALID_TOOLS = {"calculator", "get_time", "run_python", "web_search"}
VALID_PROVIDERS = {"deepseek", "zhipu"}
ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,31}")


# ---- 自定义 Agent ----

def _agent_from_dict(d: dict) -> AgentSpec:
    return AgentSpec(
        id=str(d["id"]).strip(),
        name=str(d.get("name") or d["id"]),
        description=str(d.get("description") or ""),
        system_prompt=str(d.get("system_prompt") or "你是一个乐于助人的专业助理，使用中文回答。"),
        icon=str(d.get("icon") or "🧩")[:8],
        tools=[t for t in (d.get("tools") or []) if t in VALID_TOOLS],
        preferred_provider=d.get("preferred_provider") if d.get("preferred_provider") in VALID_PROVIDERS else "deepseek",
        preferred_model=str(d.get("preferred_model") or ""),
        use_mcp=bool(d.get("use_mcp")),
        mcp_servers=[s for s in (d.get("mcp_servers") or []) if s],
        can_delegate=bool(d.get("can_delegate")),
        use_a2ui=bool(d.get("use_a2ui")),
        use_rag=bool(d.get("use_rag")),
        builtin=False,
    )


def load_agents() -> int:
    """启动时恢复自定义 Agent 并注册进 AGENTS（与内置平权），返回恢复数量。"""
    n = 0
    if AGENT_FILE.exists():
        try:
            for d in json.loads(AGENT_FILE.read_text(encoding="utf-8")):
                try:
                    spec = _agent_from_dict(d)
                    AGENTS[spec.id] = spec
                    n += 1
                except Exception:
                    continue
        except Exception:
            pass
    return n


def _save_agents() -> None:
    customs = [a.__dict__ for a in AGENTS.values() if not a.builtin]
    if not _TRACE_DIR.exists():
        _TRACE_DIR.mkdir()
    AGENT_FILE.write_text(json.dumps(customs, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_agent_payload(d: dict, exclude_id: str | None = None) -> str | None:
    """返回错误信息；None 表示合法。"""
    aid = str(d.get("id") or "").strip()
    if not ID_RE.fullmatch(aid):
        return "id 必须是 2-32 位小写字母/数字/-/_，以字母或数字开头"
    if aid != exclude_id and aid in AGENTS:
        return f"id 已存在：{aid}"
    if not str(d.get("name") or "").strip():
        return "name 不能为空"
    bad_tools = [t for t in (d.get("tools") or []) if t not in VALID_TOOLS]
    if bad_tools:
        return f"未知工具：{bad_tools}（可选 {sorted(VALID_TOOLS)}）"
    if d.get("preferred_provider") and d["preferred_provider"] not in VALID_PROVIDERS:
        return f"未知 provider：{d['preferred_provider']}（可选 {sorted(VALID_PROVIDERS)}）"
    return None


def register_agent(d: dict) -> AgentSpec:
    spec = _agent_from_dict(d)
    AGENTS[spec.id] = spec
    _save_agents()
    return spec


def update_agent(aid: str, d: dict) -> AgentSpec | None:
    old = AGENTS.get(aid)
    if not old or old.builtin:
        return None  # 内置 Agent 不可改（保证代码内 prompt/工具集不被打挂）
    d["id"] = aid  # 不允许改 id
    spec = _agent_from_dict(d)
    AGENTS[aid] = spec
    _save_agents()
    return spec


def unregister_agent(aid: str) -> bool:
    a = AGENTS.get(aid)
    if not a or a.builtin:
        return False
    AGENTS.pop(aid, None)
    _save_agents()
    return True


def agent_detail(aid: str) -> dict | None:
    """返回完整配置（含 system_prompt），供编辑表单使用。"""
    a = AGENTS.get(aid)
    if not a:
        return None
    d = a.__dict__.copy()
    d["mcp_servers"] = list(a.mcp_servers)
    return d


# ---- MCP 服务注册 ----

@dataclass
class MCPServerConfig:
    id: str
    name: str
    transport: str = "stdio"  # stdio | http
    command: str = ""  # stdio：可执行文件
    args: list[str] = field(default_factory=list)  # stdio：参数
    env: dict = field(default_factory=dict)  # stdio：额外环境变量
    url: str = ""  # http：Streamable HTTP 端点
    enabled: bool = True

    def safe_dict(self) -> dict:
        d = asdict(self)
        return d


_servers: dict[str, MCPServerConfig] = {}
BUILTIN_SERVER_ID = "builtin"


def _builtin_server() -> MCPServerConfig:
    """内置演示服务：本仓库 mcp_server/tools_server.py（calculate/now/echo）。"""
    server_script = Path(__file__).parent / "mcp_server" / "tools_server.py"
    return MCPServerConfig(
        id=BUILTIN_SERVER_ID,
        name="内置工具服务",
        transport="stdio",
        command="python3.11",
        args=[str(server_script)],
    )


def _load_servers() -> None:
    _servers.clear()
    _servers[BUILTIN_SERVER_ID] = _builtin_server()
    if MCP_FILE.exists():
        try:
            for d in json.loads(MCP_FILE.read_text(encoding="utf-8")):
                try:
                    if d.get("id") == BUILTIN_SERVER_ID:
                        continue
                    s = MCPServerConfig(
                        id=d["id"], name=str(d.get("name") or d["id"]),
                        transport=d.get("transport") if d.get("transport") in ("stdio", "http") else "stdio",
                        command=str(d.get("command") or ""), args=[str(a) for a in (d.get("args") or [])],
                        env={str(k): str(v) for k, v in (d.get("env") or {}).items()},
                        url=str(d.get("url") or ""), enabled=bool(d.get("enabled", True)),
                    )
                    _servers[s.id] = s
                except Exception:
                    continue
        except Exception:
            pass


def _save_servers() -> None:
    customs = [asdict(s) for s in _servers.values() if s.id != BUILTIN_SERVER_ID]
    if not _TRACE_DIR.exists():
        _TRACE_DIR.mkdir()
    MCP_FILE.write_text(json.dumps(customs, ensure_ascii=False, indent=2), encoding="utf-8")


def all_servers() -> list[dict]:
    _load_servers()  # 简单起见每次读盘（量小），保证与外部改动一致
    return [s.safe_dict() for s in _servers.values()]


def validate_server_payload(d: dict, exclude_id: str | None = None) -> str | None:
    sid = str(d.get("id") or "").strip()
    if not ID_RE.fullmatch(sid):
        return "id 必须是 2-32 位小写字母/数字/-/_，以字母或数字开头"
    if sid == BUILTIN_SERVER_ID or (sid != exclude_id and sid in _servers):
        return f"id 已存在：{sid}"
    if not str(d.get("name") or "").strip():
        return "name 不能为空"
    transport = d.get("transport", "stdio")
    if transport == "stdio":
        if not str(d.get("command") or "").strip():
            return "stdio 传输必须填写 command"
    elif transport == "http":
        url = str(d.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            return "http 传输必须填写以 http(s):// 开头的 url"
    else:
        return "transport 必须是 stdio 或 http"
    return None


def register_server(d: dict) -> MCPServerConfig:
    _load_servers()
    s = MCPServerConfig(
        id=str(d["id"]).strip(), name=str(d.get("name") or d["id"]),
        transport=d.get("transport", "stdio"), command=str(d.get("command") or ""),
        args=[str(a) for a in (d.get("args") or [])],
        env={str(k): str(v) for k, v in (d.get("env") or {}).items()},
        url=str(d.get("url") or ""), enabled=bool(d.get("enabled", True)),
    )
    _servers[s.id] = s
    _save_servers()
    return s


def unregister_server(sid: str) -> bool:
    _load_servers()
    if sid == BUILTIN_SERVER_ID or sid not in _servers:
        return False
    _servers.pop(sid, None)
    _save_servers()
    return True


def servers_for_agent(agent: AgentSpec) -> list[MCPServerConfig]:
    """取 Agent 挂载的 MCP 服务；未指定时默认内置工具服务（向后兼容）。"""
    _load_servers()
    if not agent.use_mcp:
        return []
    ids = agent.mcp_servers or [BUILTIN_SERVER_ID]
    out = []
    for sid in ids:
        s = _servers.get(sid)
        if s and s.enabled and s.id != BUILTIN_SERVER_ID:
            out.append(s)
        elif sid == BUILTIN_SERVER_ID:
            out.append(_servers[BUILTIN_SERVER_ID])
    return out or ([_servers[BUILTIN_SERVER_ID]] if BUILTIN_SERVER_ID in _servers else [])


def get_server(sid: str) -> MCPServerConfig | None:
    _load_servers()
    return _servers.get(sid)
