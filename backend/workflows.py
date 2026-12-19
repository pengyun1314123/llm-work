"""可视化编排：工作流（DAG）存取与执行。

- 工作流 = 节点列表（每个节点是一个 Agent）+ 边（顺序关系）。
- 执行：按拓扑顺序（这里简化为数组顺序）依次调用 orchestrator.run_agent，
  上一节点的文本输出作为下一节点的输入前缀。
- 持久化到 .traces/workflows.json，按用户隔离。
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from config import AGENTS

_FILE = Path(__file__).parent / ".traces" / "workflows.json"


def _load() -> dict[str, dict]:
    if _FILE.exists():
        try:
            return json.loads(_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save(data: dict):
    if not _FILE.parent.exists():
        _FILE.parent.mkdir()
    _FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def create(owner: str, payload: dict) -> dict:
    data = _load()
    wf = {
        "id": "wf-" + uuid.uuid4().hex[:10],
        "owner": owner,
        "name": payload.get("name", "未命名工作流"),
        "nodes": payload.get("nodes", []),  # [{"id","agent_id","label"}]
        "edges": payload.get("edges", []),  # [{"from","to"}]
        "input": payload.get("input", ""),
    }
    data[wf["id"]] = wf
    _save(data)
    return wf


def list_workflows(owner: str) -> list[dict]:
    return [w for w in _load().values() if w.get("owner") == owner]


def get(wf_id: str, owner: str) -> dict | None:
    w = _load().get(wf_id)
    return w if w and w.get("owner") == owner else None


def delete(wf_id: str, owner: str) -> bool:
    data = _load()
    w = data.get(wf_id)
    if w and w.get("owner") == owner:
        data.pop(wf_id, None)
        _save(data)
        return True
    return False


def validate(wf: dict) -> tuple[bool, str]:
    nodes = wf.get("nodes", [])
    if not nodes:
        return False, "工作流至少需要一个节点"
    for n in nodes:
        if n.get("agent_id") not in AGENTS:
            return False, f"未知 Agent：{n.get('agent_id')}"
    # 简单环检测（基于 edges 的拓扑排序）
    ids = {n["id"] for n in nodes}
    indeg = {i: 0 for i in ids}
    adj: dict[str, list[str]] = {i: [] for i in ids}
    for e in wf.get("edges", []):
        f, t = e.get("from"), e.get("to")
        if f in ids and t in ids:
            adj[f].append(t)
            indeg[t] += 1
    queue = [i for i, d in indeg.items() if d == 0]
    visited = 0
    while queue:
        cur = queue.pop()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if visited != len(ids):
        return False, "工作流存在环路"
    return True, "ok"


def execution_order(wf: dict) -> list[dict]:
    """按拓扑序返回节点。"""
    nodes = {n["id"]: n for n in wf.get("nodes", [])}
    ids = set(nodes)
    indeg = {i: 0 for i in ids}
    adj: dict[str, list[str]] = {i: [] for i in ids}
    for e in wf.get("edges", []):
        f, t = e.get("from"), e.get("to")
        if f in ids and t in ids:
            adj[f].append(t)
            indeg[t] += 1
    queue = [i for i, d in indeg.items() if d == 0]
    order = []
    while queue:
        cur = queue.pop(0)
        order.append(nodes[cur])
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    # 无边的孤立节点也包含
    for nid, n in nodes.items():
        if n not in order:
            order.append(n)
    return order
