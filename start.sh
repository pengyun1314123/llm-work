#!/usr/bin/env bash
# 启动 llm-work 后端服务。使用本机公共 Python 3.11，不建 venv。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$HOME/.local/bin/python3.11}"
PORT="${PORT:-8000}"

echo "使用解释器: $PY"
exec "$PY" -m uvicorn app:app --app-dir "$ROOT/backend" --host 127.0.0.1 --port "$PORT"
