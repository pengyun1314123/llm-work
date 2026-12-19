"""可观测性：基于 OpenTelemetry 语义的 trace/span，本地 JSONL 持久化。

- 每轮对话一个 trace（run_id），内部 span：intent / agent / tool / llm。
- 用 OTel 的标准字段（trace_id/span_id/name/attributes/duration/status）。
- 本地落盘到 backend/.traces/traces.jsonl，暴露查询接口。
- 生产可把 exporter 换成 OTLP -> Langfuse/Jaeger，代码无需改。
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

_TRACES_DIR = Path(__file__).parent / ".traces"
if not _TRACES_DIR.exists():
    _TRACES_DIR.mkdir()
_TRACE_FILE = _TRACES_DIR / "traces.jsonl"


def _new_id() -> str:
    return uuid.uuid4().hex[:16]


class Tracer:
    """轻量 tracer：记录 span 到内存 trace，结束时落盘。"""

    def __init__(self, trace_id: str | None = None):
        self.trace_id = trace_id or _new_id()
        self.spans: list[dict] = []
        self.trace_start = time.time()

    @contextmanager
    def span(self, name: str, **attributes):
        span = {
            "span_id": _new_id(),
            "trace_id": self.trace_id,
            "name": name,
            "start": time.time(),
            "attributes": attributes,
            "status": "OK",
        }
        self.spans.append(span)
        try:
            yield span
        except Exception as e:
            span["status"] = "ERROR"
            span["error"] = str(e)[:200]
            raise
        finally:
            span["duration_ms"] = round((time.time() - span["start"]) * 1000, 1)
            span["start"] = round(span["start"], 3)

    def finish(self, **attributes):
        record = {
            "trace_id": self.trace_id,
            "duration_ms": round((time.time() - self.trace_start) * 1000, 1),
            "span_count": len(self.spans),
            "attributes": attributes,
            "spans": self.spans,
        }
        with open(_TRACE_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def list_traces(limit: int = 50) -> list[dict]:
    if not _TRACE_FILE.exists():
        return []
    lines = _TRACE_FILE.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(out))


def get_trace(trace_id: str) -> dict | None:
    for t in list_traces(limit=1000):
        if t["trace_id"] == trace_id:
            return t
    return None
