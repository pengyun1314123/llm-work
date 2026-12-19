# llm-work

多模型接入 + 内置多种 Agent + 对话框交互的全能助理。当前为 **S0–S1 可运行闭环**：
意图路由 → Agent 执行 → 工具调用 → 人工确认，全程 AG-UI 风格 SSE 事件流。

## 架构

```
浏览器 frontend/index.html ──SSE(AG-UI 事件)──> backend/app.py
                                                  │
                          意图路由(intent) → Agent 编排(orchestrator) → 工具(tools)
                                                  │
                          模型网关(gateway) → DeepSeek / 智谱（OpenAI 兼容）
```

- **模型无关**：所有模型调用走 `gateway.py`，厂商差异集中在网关层，不污染 Agent 层。
- **协议先于框架**：前后端只认 AG-UI 事件，未来可把编排器换成 LangGraph/PydanticAI 而不动前端。

## 快速启动

```bash
cd /Users/apple/Desktop/gh_work/llm-work
./start.sh                      # 默认 127.0.0.1:8000
# 或指定端口：PORT=9000 ./start.sh
```

浏览器打开 `frontend/index.html`（可直接双击打开，file:// 亦可，因为走本地 HTTP 后端）。

> API Key 从 `~/.bash_profile` 的 `DEEPSEEKAPIKEY` / `ZAPIKEY` 自动读取（服务启动时加载），
> 无需在代码或 .env 里写 key。key 绝不落盘到本工程。

## 已实现特性（对应调研文档 P0）

| 特性 | 状态 | 位置 |
|---|---|---|
| 多模型统一接入（DeepSeek + 智谱） | ✅ | `backend/gateway.py` |
| 意图识别 / 路由（意图模型 + 规则降级） | ✅ | `backend/intent.py` |
| 内置 Agent 注册中心（4 个） | ✅ | `backend/config.py` |
| Agent 编排与工具调用 | ✅ | `backend/orchestrator.py` |
| SSE 流式返回（AG-UI 事件） | ✅ | `backend/events.py` `backend/app.py` |
| 人工确认（Human-in-the-loop） | ✅ | `backend/orchestrator.py` |
| 会话与上下文管理 | ✅ | `backend/app.py`（内存，可换 Redis） |
| 对话框 UI（流式/工具卡/确认卡/会话切换） | ✅ | `frontend/index.html` |
| 模型连通性自测 | ✅ | `/api/test-model` |

## 内置 Agent

| id | 名称 | 工具 | 默认模型 |
|---|---|---|---|
| general | 通用助理 | web_search | deepseek |
| coder | 编程助手 | run_python, web_search | deepseek |
| writer | 写作助手 | — | zhipu |
| analyst | 数据分析助手 | calculator | deepseek |

## API

- `GET /api/health` — 健康检查与各 provider key 就绪状态
- `GET /api/providers` — 模型列表
- `GET /api/agents` — Agent 目录
- `POST /api/chat` — SSE 事件流（body: `{message, threadId?, provider?, model?}`）
- `POST /api/confirm` — 提交人工确认（body: `{runId, toolCallId, approved}`）
- `GET/DELETE /api/threads[/:id]` — 会话管理
- `POST /api/test-model` — 模型连通性自测（body: `{provider, model?}`）

## 测试

```bash
cd backend
~/.local/bin/python3.11 -m pytest tests/ -q       # 14 passed（含真实 API 端到端）
```

## 目录

```
backend/     应用与测试（config/events/gateway/intent/tools/orchestrator/app）
frontend/    交互式能力验证页面（index.html）+ 验证规划（README.md）
docs/        开源调研、特性清单与选型建议
```

## 后续（S2–S4）

接入真实工具（联网搜索/MCP）、长期记忆（Mem0）、鉴权与多租户、可观测（Langfuse）、
多 Agent 协作（A2A）、生成式 UI（A2UI）。详见 `docs/开源调研-特性清单与选型建议.md` 第 5 节。
