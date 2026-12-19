#!/usr/bin/env bash
# 启动 llm-work 后端服务。使用本机公共 Python 3.11，不建 venv。
# API Key（DEEPSEEKAPIKEY / ZAPIKEY）从 ~/.bash_profile 加载（仅读取，不写盘）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$HOME/.local/bin/python3.11}"
PORT="${PORT:-8000}"

# 非交互 shell 不加载 .bash_profile：这里把缺失的 key 从中导出
for VAR in DEEPSEEKAPIKEY ZAPIKEY DEEPSEEK_API_KEY ZHIPU_API_KEY; do
  if [ -z "${!VAR:-}" ] && [ -f "$HOME/.bash_profile" ]; then
    LINE="$(grep -E "^export ${VAR}=" "$HOME/.bash_profile" | tail -1 || true)"
    if [ -n "$LINE" ]; then eval "$LINE"; fi
  fi
done

if [ -z "${ZAPIKEY:-}" ] && [ -z "${ZHIPU_API_KEY:-}" ]; then
  echo "警告：未找到智谱 ZAPIKEY，长期记忆（embedding）将不可用，对话功能不受影响。"
fi

echo "使用解释器: $PY"
exec "$PY" -m uvicorn app:app --app-dir "$ROOT/backend" --host 127.0.0.1 --port "$PORT"
