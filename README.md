# llm-work

多模型接入 + 内置多种 Agent + 对话框交互的全能助理。**S0–S5 完整可运行闭环**：
意图路由 → Agent 执行 → 工具调用（内置/MCP/沙箱/RAG）→ 人工确认 → 多 Agent 协作 → 生成式 UI，
全程 AG-UI 风格 SSE 事件流，支持断线续传、智能选模、成本控制、语音/图片、定时任务、插件与可视化编排。
已具备长期记忆、JWT 多租户隔离、OpenTelemetry 可观测。**31 个测试全通过**。

## 架构

```
浏览器 frontend/index.html ──SSE(AG-UI 事件 + id 序号)──> backend/app.py
                                                  │  JWT 鉴权 + 按用户隔离 + 断点续传缓冲(resume)
        ┌─────────────────────────────────────────┼─────────────────────────────────┐
   意图路由(intent) → Agent 编排(orchestrator) → 工具层                          观测(observability)
        │                    │                    ├─ 内置 tools + 代码沙箱(sandbox)  └─ trace/span → JSONL
   长期记忆(mem0+Qdrant)   A2A 委派(a2a)         ├─ MCP 外部工具(mcp_client)        成本(routing_policy)
   RAG 知识库(rag+Qdrant)  A2UI 生成式UI(a2ui)  ├─ RAG 检索(rag)                   选模(routing_policy)
   插件市场(plugins)      工作流编排(workflows)  └─ 人工确认(HITL)                  定时推送(scheduler)
                                                  │
                          模型网关(gateway) → DeepSeek / 智谱（OpenAI 兼容，含 glm-4v 视觉）
```

- **模型无关**：所有模型调用走 `gateway.py`，厂商差异集中在网关层，不污染 Agent 层。
- **协议先于框架**：前后端只认 AG-UI 事件，未来可把编排器换成 LangGraph/PydanticAI 而不动前端。
- **三协议协同**：MCP 接工具、A2A 做 Agent 间委派、A2UI 生成式 UI、AG-UI 面向用户。
- **可恢复流**：Agent 执行与 SSE 推送解耦，事件带序号写缓冲，断线凭 `Last-Event-ID` 续传不重跑。

## 快速启动

```bash
cd /Users/apple/Desktop/gh_work/llm-work
./start.sh                      # 默认 127.0.0.1:8000
# 或指定端口：PORT=9000 ./start.sh
```

浏览器打开 `frontend/index.html`（可直接双击打开，file:// 亦可，因为走本地 HTTP 后端）。

**Agent 后台页**：打开 `frontend/agents.html`（或对话页顶栏【⚙️ Agent 后台】）查看已连接 Agent
卡片列表（能力徽章 / 工具清单 / 默认模型），点击卡片即跳转对话页并指定该 Agent 对话（跳过意图路由）。

> API Key 从 `~/.bash_profile` 的 `DEEPSEEKAPIKEY` / `ZAPIKEY` 自动读取（服务启动时加载），
> 无需在代码或 .env 里写 key。key 绝不落盘到本工程。

## 已实现特性（对应调研文档 P0–P2，S0–S5）

| 特性 | 阶段 | 位置 |
|---|---|---|
| 多模型统一接入（DeepSeek + 智谱） | P0/S1 | `backend/gateway.py` |
| 意图识别 / 路由（意图模型 + 规则降级） | P0 | `backend/intent.py` |
| 内置 Agent 注册中心（4 个 + 视觉） | P0 | `backend/config.py` |
| **动态 Agent 注册（A2A Card 语义，热插拔，后台页可视化管理）** | P0 | `backend/registry.py` `frontend/agents.html` |
| **MCP 服务注册中心（stdio/http 双传输，Agent 可挂载多个服务）** | P1 | `backend/registry.py` `backend/mcp_client.py` |
| Agent 编排与工具调用 | P0 | `backend/orchestrator.py` |
| SSE 流式返回（AG-UI 事件，带序号） | P0 | `backend/events.py` `backend/app.py` |
| 人工确认（Human-in-the-loop，含竞态修复） | P0 | `backend/orchestrator.py` |
| 会话与上下文管理 | P0 | `backend/app.py`（内存，可换 Redis） |
| 对话框 UI（流式/工具卡/确认卡/会话切换） | P0 | `frontend/index.html` |
| **MCP 真实外部工具**（stdio 协议） | P1/S2 | `backend/mcp_client.py` `backend/mcp_server/tools_server.py` |
| **长期记忆**（mem0 + 本地 Qdrant，应用侧硬隔离） | P1/S2 | `backend/memory.py` |
| **记忆权重与遗忘**（种子画像初始化、使用强化 +0.15、半衰期 14 天衰减、低权重遗忘） | P1 | `backend/memory.py`（score/reinforce/decay_and_forget） |
| **JWT 鉴权 + 多租户隔离** | P1/S3 | `backend/auth.py` `backend/app.py` |
| **可观测性**（OTel 语义 trace/span → JSONL） | P1/S3 | `backend/observability.py` |
| **流式可恢复**（断线续传，不重跑 Agent） | P1/S3 | `backend/resume.py` + 前端重连 |
| **智能选模 + 成本控制**（复杂度→模型，token/成本看板） | P1/S3 | `backend/routing_policy.py` |
| **多 Agent 协作 A2A**（Agent Card + 委派） | P2/S4 | `backend/a2a.py` |
| **生成式 UI A2UI**（声明式组件树） | P2/S4 | `backend/a2ui.py` + 前端渲染器 |
| **RAG 知识库**（文档切分 + 智谱 embedding + Qdrant；本地/远端双知识源混合召回） | P2/S4 | `backend/rag.py` |
| **代码沙箱**（AST 白名单 + 受限 builtins） | P2/S4 | `backend/sandbox.py` |
| **语音输入 / 朗读**（Web Speech API） | P2/S5 | 前端 `index.html` |
| **图片理解多模态**（glm-4v-flash） | P2/S5 | `backend/vision.py` |
| **定时任务 / 主动触达**（interval/daily + SSE 推送） | P2/S5 | `backend/scheduler.py` |
| **插件市场**（声明式 manifest + 启停） | P2/S5 | `backend/plugins/` `backend/plugins.py` |
| **可视化编排**（工作流 DAG + 拓扑执行） | P2/S5 | `backend/workflows.py` + 前端编排面板 |
| 模型连通性自测 | — | `/api/test-model` |

## 内置 Agent

| id | 名称 | 工具 | 默认模型 | 特殊能力 |
|---|---|---|---|---|
| general | 通用助理 | web_search + rag_search | deepseek | A2A 委派、RAG 检索 |
| coder | 编程助手 | run_python（沙箱）+ web_search + MCP | deepseek | MCP 外部工具、代码沙箱 |
| writer | 写作助手 | — | zhipu | — |
| analyst | 数据分析助手 | calculator + render_ui | deepseek | A2UI 生成式 UI |
| vision | 视觉助手 | （图片→glm-4v-flash） | zhipu | 图片理解（走 image 字段，非注册 Agent） |

## API

- `GET /api/health` — 健康检查与各 provider key 就绪状态
- `GET /api/providers` — 模型列表
- `GET /api/agents` / `GET /api/agent-cards` / `/.well-known/agent.json` — Agent 目录 / A2A 能力发现
- `POST /api/login` / `GET /api/me` — JWT 登录与当前用户
- `POST /api/chat` — SSE 事件流（body: `{message, threadId?, provider?, model?, runId?, autoModel?, image?}`；
  Header `Last-Event-ID` 断点续传；Bearer token 决定用户；响应头 `X-Run-Id`）
- `POST /api/confirm` — 提交人工确认（body: `{runId, toolCallId, approved}`）
- `GET/DELETE /api/threads[/:id]` — 会话管理（按用户隔离）
- `GET /api/memory` / `POST /api/memory/add` / `POST /api/memory/search` — 长期记忆
- `GET /api/traces` / `GET /api/traces/{id}` — 可观测 trace 查询
- `GET /api/cost` — 成本看板（估算）
- `POST /api/rag/ingest` / `POST /api/rag/search` / `GET /api/rag/stats` — RAG 知识库
- `POST /api/kb/upload`（md/txt/pdf 文件导入）· `GET/PUT/DELETE /api/kb/chunks`（片段级 CRUD，编辑即重新向量化）· `GET /api/kb/documents` · `DELETE /api/kb/document` · `POST /api/kb/search`（检索试验场）· `GET /api/kb/remote` / `POST /api/kb/remote/bind`（智谱远端知识库绑定，rag_search 混合召回本地+远端）
- `GET /api/events` — 主动消息推送 SSE（定时任务触发时推送）
- `GET/POST /api/schedules` / `POST /api/schedules/{id}/toggle` / `DELETE /api/schedules/{id}` — 定时任务
- `GET /api/plugins` / `POST /api/plugins/{id}/toggle` — 插件市场
- `GET/POST /api/workflows` / `DELETE /api/workflows/{id}` / `POST /api/workflows/{id}/run` — 可视化编排
- `POST /api/test-model` — 模型连通性自测

## 测试

```bash
cd backend
~/.local/bin/python3.11 -m pytest tests/ -q       # 31 passed（含真实 API 端到端）
```

> **手动验收**：完整功能测试清单（S0–S5 共 40+ 项，含操作步骤、curl 命令与预期结果）见
> [`docs/S0-S5测试清单.md`](docs/S0-S5测试清单.md)。

## 演示入口

- 前端右上角点击用户 chip 可登录，验证多租户隔离。**测试账号**：`alice` / `bob` / `carol` / `dave`（密码均为 `123456`）、`admin`（密码 `admin123`）。
- **智能选模**：勾选 topbar 的"智能选模"，简单问题走 glm-4-flash、复杂问题走 deepseek-reasoner；点 💰 看成本。
- **语音/图片**：composer 左侧 🎤 语音输入、🖼️ 上传图片走视觉模型；右侧 🔊 开启朗读。
- **编排**：点 topbar 🧩 编排，添加节点排序、配置插件、保存并执行工作流。
- MCP 工具由后端以 stdio 自动拉起 `mcp_server/tools_server.py`（calculate/now/echo）。

## 目录

```
backend/
  app.py / config.py / events.py / gateway.py / intent.py / tools.py
  logging_setup.py       分级日志（logs/ 目录，按天滚动，保留 14 天）
  registry.py            动态注册中心（自定义 Agent 热插拔 + MCP 服务注册，数据 .traces/agents.json 与 mcp_servers.json）
  debug.py               调试系统（长期记忆/短期记忆/会话上下文结构体，仅登录用户）
  orchestrator.py        编排核心（HITL / 委派 / RAG / A2UI / 多模态 / 插件注入）
  mcp_client.py + mcp_server/tools_server.py   MCP 真工具
  memory.py              长期记忆（mem0 + 本地 Qdrant，数据 .mem0_data/）
  auth.py                JWT 鉴权
  observability.py       trace/span（数据 .traces/）
  resume.py              断点续传事件缓冲
  routing_policy.py      智能选模 + 成本估算（数据 .traces/costs.jsonl）
  sandbox.py             代码沙箱
  rag.py                 RAG 知识库（数据 .rag_data/；文档/片段管理、文件解析、智谱远端库混合召回）
  vision.py              图片理解（glm-4v-flash）
  scheduler.py           定时任务 + 主动推送总线
  plugins/ + plugins.py  插件市场（声明式 manifest）
  workflows.py           可视化编排（工作流 DAG）
  a2a.py / a2ui.py       多 Agent 协作 / 生成式 UI
  tests/                 31 个测试
frontend/   对话页（index.html）+ Agent 后台（agents.html）+ 调试系统（debug.html）+ 知识库管理（kb.html）+ 验证规划（README.md）
docs/       开源调研、特性清单与选型建议
```

## 运行时数据（均已 gitignore）

`backend/.mem0_data/`（记忆）、`.rag_data/`（向量库）、`.traces/`（trace/成本/调度/插件/工作流状态）、`backend/logs/`（分级日志）。
临时文件与 `.workbuddy/`（工作记忆）也已排除，不会进 git。

## 日志（参考业内惯例）

日志由 `backend/logging_setup.py` 统一管理，输出到 `backend/logs/`，按天滚动、保留 14 天：

| 文件 | 级别 | 用途 |
|---|---|---|
| `debug.log` | DEBUG+ | 全量细节，排查问题用（含消息摘要、意图分类细节） |
| `app.log` | INFO+ | 业务主日志：登录、chat 链路、Agent 编排、LLM 调用、工具执行 |
| `error.log` | ERROR+ | 仅错误 + 堆栈，告警巡检用 |
| `access.log` | INFO | HTTP 访问日志（nginx 风格：IP "METHOD path" 状态 耗时 user） |

关键设计（业内标准做法）：
- **request_id 贯穿调用链**：中间件为每个请求生成 `req-xxx`（contextvars 透传），一条日志链可从收到请求一直串到 Agent 编排完成；响应头带 `X-Request-Id` 方便前端关联。
- **统一格式**：`[时间] [级别] [模块] [文件:行号] [rid=...] 消息`。
- **敏感信息不落盘**：密码、API key 不进日志；用户消息在 INFO 层只记长度，debug 层记 200 字摘要。
- **第三方库降噪**：httpx/mem0/posthog/qdrant 等压到 WARNING，业务主日志不被 SDK 细节淹没。
- **级别可调**：环境变量 `LOG_LEVEL=DEBUG` 覆盖默认 INFO。

## 下一步可选增强

真实联网搜索工具（替换 web_search 模拟）、Langfuse/OTLP 远程导出（trace 现落本地 JSONL）、
resume 缓冲换 Redis Stream（现为内存）、接入真实 RAGFlow 知识库、语音 TTS 换云端高质量音色。
详见 `docs/开源调研-特性清单与选型建议.md`。
当前 trace / 成本 / 调度均为轻量自研实现，生产可无痛换成成熟服务。
