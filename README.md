# llm-work

本工程目标是实现一个llm对话系统上面的全流程工作，相关架构可以直接或简单调整后即可接入生产环境，主要在多woker无状态场景下面使用。
支持多agent长程任务等。支持trace记录以及后续的自进化模型升级等工作。中间部分长程任务产物视需求可以存S3对象存储，发送对应链接给客户端做后续处理。

多模型接入 + 内置多种 Agent + 对话框交互的全能助理。**S0–S5 完整可运行闭环**：
意图路由 → Agent 执行 → 工具调用（内置/MCP/沙箱/RAG）→ 人工确认 → 多 Agent 协作 → 生成式 UI，
全程 AG-UI 风格 SSE 事件流，支持断线续传、智能选模、成本控制、语音/图片、定时任务、插件与可视化编排。
已具备长期记忆、JWT 多租户隔离、OpenTelemetry 可观测、Redis 存储分层（会话/任务跨重启，降级内存）、可恢复任务（工作流异步执行 + MQ 完成通知，**MQ 为 Redis Streams 消费组，要求服务端 ≥5.0，低版本自动降级 Pub/Sub,视实际需求后续可升级为RabbitMQ等专业MQ**）、Redis 管理页（数据查看/编辑 + Topic 状态）。**41 个测试全通过**。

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
| 意图路由（轻量模型分类到 Agent + 置信度/理由可视化 + 关键词降级；仅按当前消息分类，不混入历史话题以免上文污染） | P0 | `backend/intent.py` |
| 对话框 UI（流式/工具卡/确认卡/会话切换；展示 `rag_gate` 门控未检索原因） | P0 | `frontend/index.html` |
| **会话标题自动生成**（session id 创建时唯一确定且不变；独立 `title` 字段用轻量模型总结对话主题，只生成一次、生成后锁定；触发条件：当前会话聊满 5 轮或切换新对话时对旧会话补生成；模型失败降级为首条用户消息前缀；经 `thread_titled` 推送实时刷新列表） | S3 | `backend/title.py` `backend/app.py` `backend/store.py` `frontend/index.html` |
| **分层记忆 / 经历记忆**（L0 原始对话随会话 TTL 7 天热窗口（原文另有 .data/raw JSONL 永久归档）→ L1 会话摘要 episode **SQLite episodic.db 事实源无 TTL 永久保留**（Redis 仅热缓存镜像，启动时自动回填旧版仅 Redis 的数据）→ L2 主题聚合块 → L3 事实画像 mem0；与事实画像严格分离、回答「聊过什么」不污染画像；只生成一次，满 5 轮或切换对话触发，模型失败降级为用户消息要点；注入复用现有智谱 embedding-3 + Qdrant 独立 collection 与关键词（FTS5 trigram 中文子串 + bigram Jaccard）双通道 RRF 融合 + 半衰期时效衰减 + 条数/字符预算，附「与当前对话冲突以当前对话为准」声明；episode 独立删除/单条管理、L1→L2 手动主题聚合；调试页分层视图可视化） | S3 | `backend/episodic.py` `backend/summary.py` `backend/app.py` `backend/store.py` `backend/orchestrator.py` `backend/debug.py` `frontend/index.html` `frontend/debug.html` |
| **MCP 真实外部工具**（stdio 协议） | P1/S2 | `backend/mcp_client.py` `backend/mcp_server/tools_server.py` |
| **长期记忆**（mem0 + 本地 Qdrant，应用侧硬隔离） | P1/S2 | `backend/memory.py` |
| **可恢复任务**（任务注册表：running/done/failed/interrupted；跨重启遗留任务启动恢复，`AUTO_RESUME_TASKS=1` 全局自动继续或按用户设置，页面可手动继续/放弃） | S3+ | `backend/tasks.py` `backend/store.py` |
| **统一存储层 Redis（热）+ SQLite（episode 事实源）+ 内存降级**（会话/run 缓冲/任务/用户设置走 Redis 热缓存；分层记忆 episode 以 SQLite `.data/episodic.db` 为事实源——无 TTL 永久保留 + FTS5 trigram 中文检索，Redis 仅热镜像，Redis 不可用自动降级内存；health 上报后端状态） | S3+ | `backend/store.py` |
| **后台异步任务 + MQ 通知**（工作流改为异步：立即返回 taskId，完成/失败经 MQ → /api/events 推送前端 toast。MQ 三级：**Redis ≥5.0 → Streams 消费组**（XADD 持久化 24h/maxlen 2000、桥接 XREADGROUP+XACK at-least-once、崩溃遗留 pending 重启领回重投）；**<5.0 → 自动降级 Pub/Sub**（即发即失）；**无 Redis → 进程内 PushBus**。上层统一 `store.notify()` 单入口，前端零感知可切换） | S3+ | `backend/store.py` `backend/app.py`（_run_workflow_bg） |
| **记忆写入治理**（四层管线：启发式规则闸门 → 事实性/置信度准入与冲突裁决 → mem0 LLM 语义抽取只存事实摘要（ADD/UPDATE/DELETE/NOOP）→ 后台异步写入不阻塞首字；注入截断 120 字并按置信度筛选；单用户 200 条封顶按权重淘汰） | P1 | `backend/memory.py`（is_worth_memorizing/judge_candidate/add_conversation/prune_over_cap） |
| **记忆准入与冲突治理**（规则闸门排除假设/玩笑/角色扮演/测试话术 → 一次 LLM 事实性/置信度准入（<0.6 拒写，fail-closed）+ 冲突裁决；矛盾且非明确纠正 → 登记待澄清并在下一轮 system prompt 让助理反问，不自动覆盖；明确纠正的旧事实标 `superseded` 留审计；注入按 相关度×置信度×权重×时效 筛选，仅入选条目强化，附"冲突以当前对话为准"声明） | P1 | `backend/memory.py`（is_fact_like/judge_candidate/search_facts/mark_superseded/pending_clarification）`backend/app.py` `backend/orchestrator.py` |
| **记忆权重与遗忘**（种子画像初始化、使用强化 +0.15、半衰期 14 天衰减、低权重遗忘） | P1 | `backend/memory.py`（score/reinforce/decay_and_forget） |
| **JWT 鉴权 + 多租户隔离** | P1/S3 | `backend/auth.py` `backend/app.py` |
| **可观测性**（OTel 语义 trace/span → JSONL） | P1/S3 | `backend/observability.py` |
| **流式可恢复**（断线续传，不重跑 Agent） | P1/S3 | `backend/resume.py` + 前端重连 |
| **智能选模 + 成本控制**（复杂度→模型，token/成本看板） | P1/S3 | `backend/routing_policy.py` |
| **多 Agent 协作 A2A**（Agent Card + 委派） | P2/S4 | `backend/a2a.py` |
| **生成式 UI A2UI**（声明式组件树） | P2/S4 | `backend/a2ui.py` + 前端渲染器 |
| **RAG 知识库**（句级智能切分：中英句边界对齐 + PDF 断词修复 + 缩写保护；智谱 embedding + Qdrant；本地/远端双知识源混合召回；**按需触发治理**：相关度阈值 `MIN_RAG_SCORE=0.35` 过滤低分噪声 + `should_retrieve` 门控只在主题相关时挂载 rag_search 工具/注入清单 + 工具描述与清单注入措辞收紧，闲聊/常识/无关问题一轮直答不检索） | P2/S4 | `backend/rag.py` `backend/orchestrator.py` |
| **知识库管理页**（文件导入 md/txt/pdf、片段级增删改即重新向量化、智谱远端库绑定、检索试验场） | S4+ | `frontend/kb.html` |
| **调试系统页**（长期记忆权重/置信度/取代与待澄清状态、单条手动删除、短期记忆时间线、会话上下文结构体预览；双栏各占一半宽度） | S7 | `backend/debug.py` `frontend/debug.html` `backend/memory.py` |
| **Redis 管理页**（llmwork:* 数据概览/键浏览/在线编辑/删除/改 TTL，编辑保留原 TTL；Topic 状态：生产者/消费者登记、实时订阅数、最近消息环形日志；仅 admin，Redis 不可用时兜底查看内存数据） | S12 | `backend/redisadmin.py` `frontend/redis.html` |
| **代码沙箱**（AST 白名单 + 受限 builtins） | P2/S4 | `backend/sandbox.py` |
| **语音输入 / 朗读**（Web Speech API） | P2/S5 | 前端 `index.html` |
| **图片理解多模态**（glm-4v-flash） | P2/S5 | `backend/vision.py` |
| **定时任务 / 主动触达**（interval/daily + SSE 推送） | P2/S5 | `backend/scheduler.py` |
| **插件市场**（声明式 manifest + 启停） | P2/S5 | `backend/plugins/` `backend/plugins.py` |
| **可视化编排**（工作流 DAG + 拓扑执行） | P2/S5 | `backend/workflows.py` + 前端编排面板 |
| **后训练数据采集底座 M1**（run 收尾全量 messages 落 raw JSONL，独立于 Redis TTL；消息级 👍/👎 反馈自动内嵌上下文；双答案对比采集组：按用户开关、两模型候选、仅主动点选落 DPO 偏好对；全部 best-effort 不影响聊天链路） | M1（自进化） | `backend/dataset.py` `backend/orchestrator.py`（capture hook）`frontend/index.html` |
| **后训练数据治理 M2**（PII/密钥脱敏 + 去重 + LLM-as-judge 双过评审——交换顺序防位置偏置，金标/near-tie/冲突/失败分层，near-tie 与冲突永不导出；用户 `trainingOptOut` 退出采集；四格式导出：智谱 SFT/DPO、ShareGPT、TRL DPO；管理页仅 admin） | M2（自进化） | `backend/curate.py` `frontend/dataset.html` |
| **百炼托管微调对接 M3**（训练通道 2026-11 起为阿里云百炼——原智谱 Finetune API 已下线；数据集版本快照锁定 → `/api/v1/files` 上传 → `/api/v1/fine-tunes` 创建 SFT/DPO 任务（LoRA/全参，超参透传）→ 任务状态轮询 → checkpoint 列举/发布 → `/api/v1/deployments` 部署（lora 按 Token 计费）→ `BAILIAN_FT_MODEL` 环境变量注册为可调用 provider；任务台账 jobs.jsonl 本地可追溯；**评测门禁与灰度未实现**，Key 需用户自配） | M3（自进化，对接层完成） | `backend/training.py` `backend/config.py`（bailian provider）`frontend/dataset.html` |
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
- `GET /api/agents` / `GET /api/agent-cards` / `/.well-known/agent.json` — Agent 目录 / A2A 能力发现（含自定义 Agent，实时生效）
- `POST /api/agents` / `GET/PUT/DELETE /api/agents/{id}` — 自定义 Agent 注册（A2A Card 语义，热插拔，持久化重启不丢；内置 Agent 不可改删）
- `GET/POST/DELETE /api/mcp-servers` / `POST /api/mcp-servers/{id}/test` — MCP 服务注册（stdio/http）与连通测试
- `POST /api/login` / `GET /api/me` — JWT 登录与当前用户
- `POST /api/chat` — SSE 事件流（body: `{message, threadId?, provider?, model?, runId?, autoModel?, image?}`；
  Header `Last-Event-ID` 断点续传；Bearer token 决定用户；响应头 `X-Run-Id`）
- `POST /api/confirm` — 提交人工确认（body: `{runId, toolCallId, approved}`）
- `GET/DELETE /api/threads[/:id]` / `POST /api/threads/{id}/title` / `POST /api/threads/{id}/summary` — 会话管理（按用户隔离；`GET` 列表/详情返回 `title` 与 `summary`；`POST .../title` 触发一次标题+摘要生成，`POST .../summary` 单独触发摘要；均幂等只改一次）
- `GET /api/episodes` / `DELETE /api/episodes/{id}` / `POST /api/episodes/consolidate` — 分层记忆管理（按用户隔离；查看 L1/L2 episode 与检索策略统计、单条删除、触发 L1→L2 主题聚合）；调试页另有 `GET /api/debug/episodes`
- `GET /api/memory` / `POST /api/memory/add` / `POST /api/memory/search` — 长期记忆
- `GET /api/traces` / `GET /api/traces/{id}` — 可观测 trace 查询
- `GET /api/cost` — 成本看板（估算）
- `POST /api/rag/ingest` / `POST /api/rag/search` / `GET /api/rag/stats` — RAG 知识库
- `POST /api/kb/upload`（md/txt/pdf 文件导入）· `GET/PUT/DELETE /api/kb/chunks`（片段级 CRUD，编辑即重新向量化）· `GET /api/kb/documents` · `DELETE /api/kb/document` · `POST /api/kb/search`（检索试验场）· `GET /api/kb/remote` / `POST /api/kb/remote/bind`（智谱远端知识库绑定，rag_search 混合召回本地+远端）
- `GET /api/debug/profile` / `GET /api/debug/memory` / `DELETE /api/debug/memory/{item_id}` / `GET /api/debug/threads[/{tid}]` — 调试系统（用户档案/长期记忆权重详情/按条删除指定记忆（严格校验归属，防跨用户删除）/短期记忆与会话上下文结构体；仅登录用户，按用户隔离）
- `GET /api/redisadmin/overview` / `GET /api/redisadmin/keys` / `GET /api/redisadmin/key` — Redis 管理概览 / 键列表（SCAN）/ 键详情（仅 admin；只允许 llmwork:* 前缀）
- `PUT /api/redisadmin/key`（编辑：string 整值 / hash 整表或单字段 / list·set 整表；未显式传 TTL 时保留原 TTL）· `POST /api/redisadmin/key/ttl` · `DELETE /api/redisadmin/key` — 键编辑 / 改 TTL / 删除
- `GET /api/redisadmin/topics` — Topic 状态（只查 llmwork:notify:{uid}：生产者/消费者代码登记、MQ 模式（stream/pubsub/bus + 服务端版本与 Streams 最低版本 5.0）、stream 模式下 XLEN/pending/消费者/真实历史 XRANGE、桥接与 PushBus 统计）
- `GET /api/events` — 主动消息推送 SSE（定时任务推送 + 后台任务完成/失败 MQ 事件；支持 `?token=` 查询参数鉴权，供 EventSource 使用）
- `GET /api/tasks[?status=]` / `POST /api/tasks/{id}/resume` / `POST /api/tasks/{id}/cancel` — 可恢复任务列表 / 手动继续 / 放弃
- `GET/PUT /api/settings` — 用户设置（`resumeUnfinished`：重启后自动继续未完成任务；`compareGroup`：双答案对比采集组开关，存 Redis）
- `GET/POST /api/schedules` / `POST /api/schedules/{id}/toggle` / `DELETE /api/schedules/{id}` — 定时任务
- `GET /api/plugins` / `POST /api/plugins/{id}/toggle` — 插件市场
- `GET/POST /api/workflows` / `DELETE /api/workflows/{id}` — 可视化编排
- `POST /api/workflows/{wf_id}/run` — **异步执行**：立即返回 `{taskId, status:"running"}`，后台逐节点执行，完成/失败经 MQ（Redis Pub/Sub → /api/events）推送前端；进度与结果存任务记录，【📋 任务】面板可查
- `POST /api/test-model` — 模型连通性自测
- `POST /api/feedback` — 消息级 👍/👎 反馈（body: `{runId, rating:"up"|"down", threadId?, comment?}`；自动回查内嵌该 run 完整 messages 落 `.data/feedback.jsonl`）
- `POST /api/compare` — 双答案对比采集：两个不同模型各生成一个候选（纯文本单轮，不带工具），返回 `{runId, candidates:[{id:"A|B",provider,model,text,error}]}`
- `POST /api/compare/choose` — 用户主动点选（body: `{runId, candidateId:"A"|"B"}`）：chosen/rejected 偏好对落 `.data/dpo_pairs.jsonl`，chosen 写入会话历史；未点选的对比不产生数据
- `GET /api/dataset/stats` — 治理概览（raw/curated/导出文件清单；仅 admin）
- `POST /api/dataset/curate` — 运行治理管线（body: `{judge?, judgeProvider?, judgeModel?, limit?}`：脱敏 → 去重 → judge 双过评审分层 → curated 落盘；仅 admin）
- `GET /api/dataset/export?format=zhipu-sft|zhipu-dpo|sharegpt|trl-dpo&tier=gold|all` — 导出训练集到 `.data/exports/`（gold=人工+judge 一致；all 额外含 unjudged 银标；near-tie/冲突/judge 失败永不导出；仅 admin）
- `GET /api/dataset/download?name=<file>&token=<jwt>` — 导出文件下载（`<a>` 标签走查询参数鉴权，同 /api/events 模式；仅 admin）
- `GET /api/training/config` — 百炼对接配置状态（Key 是否已配 / 端点 / 支持的 training_type；仅 admin）
- `POST /api/training/version` + `GET /api/training/versions` — 训练数据集版本快照（从 curated 金标锁定，产物 `.data/training/versions/<名>/`；仅 admin）
- `POST /api/training/upload` — 上传版本文件到百炼（purpose=fine-tune，返回 file_id；仅 admin）
- `POST /api/training/job` — 创建百炼调优任务（body: `{model, trainingType, fileIds, hyperParameters?, jobName?, suffix?, validationFileId?}`；**提交即产生训练费用**；仅 admin）
- `GET /api/training/job/{job_id}` / `POST /api/training/job/{job_id}/cancel` — 任务状态轮询 / 取消；`GET .../checkpoints` + `POST .../export-checkpoint` — 快照列举与发布（仅 admin）
- `POST /api/training/deploy` / `GET /api/training/deploy/{deployed_model}` — 部署（plan=lora 按 Token 计费）与状态查询；RUNNING 后设 `BAILIAN_FT_MODEL` 重启即可对话调用（仅 admin）
- 用户设置 `trainingOptOut`（PUT /api/settings）— 退出训练数据采集：治理管线跳过该用户全部数据

## 测试

```bash
cd backend
~/.local/bin/python3.11 -m pytest tests/ -q       # 76 个测试（35 个采集/治理/训练测试离线运行；含真实 API 端到端）
```

> **手动验收**：完整功能测试清单（S1–S12 共 124 项，含操作步骤、curl 命令与预期结果）见
> [`docs/S0-S5测试清单.md`](docs/S0-S5测试清单.md)。

## 演示入口

- 前端右上角点击用户 chip 可登录，验证多租户隔离。**测试账号**：`alice` / `bob` / `carol` / `dave`（密码均为 `123456`）、`admin`（密码 `admin123`）。
- **智能选模**：勾选 topbar 的"智能选模"，简单问题走 glm-4-flash、复杂问题走 deepseek-reasoner；点 💰 看成本。
- **语音/图片**：composer 左侧 🎤 语音输入、🖼️ 上传图片走视觉模型；右侧 🔊 开启朗读。
- **编排**：点 topbar 🧩 编排，添加节点排序、配置插件、保存并执行工作流；面板内还有"📚 我的私有知识库"快速入库区（完整管理页见 `frontend/kb.html`：文件导入/片段编辑/智谱远端库绑定）。
- **调试系统**：打开 `frontend/debug.html`（或 Agent 后台【🔍 调试系统】），登录后查看长期记忆权重、短期记忆时间线与会话上下文结构体。
- **Redis 管理**：打开 `frontend/redis.html`（仅 admin，admin123），可查看/编辑/删除 llmwork:* 数据、手动改 TTL，并观察 Topic（llmwork:notify:*）的生产者/消费者与最近消息；跑一个工作流后回来刷新，最近消息日志就会出现 MQ 事件。
- **后训练采集（M1）**：每条助手回复下方有 👍/👎 反馈条（点选即记录，与该轮完整上下文关联）；📋 任务面板设置区可开启「双答案对比采集」，开启后发送消息会生成两个模型的候选回答，点选更佳者即落一条 DPO 偏好对（仅主动点选才记录）。
- **数据治理（M2）**：打开 `frontend/dataset.html`（或 topbar【🧪 数据治理】，仅 admin），可运行治理管线（脱敏/去重/judge 双过评审）、查看金标统计、导出智谱 SFT/DPO、ShareGPT、TRL 格式训练集并下载；用户可在设置中开启 `trainingOptOut` 退出采集。
- MCP 工具由后端以 stdio 自动拉起 `mcp_server/tools_server.py`（calculate/now/echo）。

## 目录

```
backend/
  app.py / config.py / events.py / gateway.py / intent.py / tools.py
  logging_setup.py       分级日志（logs/ 目录，按天滚动，保留 14 天）
  registry.py            动态注册中心（自定义 Agent 热插拔 + MCP 服务注册，数据 .traces/agents.json 与 mcp_servers.json）
  debug.py               调试系统（长期记忆/短期记忆/会话上下文结构体，仅登录用户）
  redisadmin.py          Redis 管理与 Topic 状态 API（llmwork:* 键查看/编辑/删除 + 生产消费观测，仅 admin）
  orchestrator.py        编排核心（HITL / 委派 / RAG / A2UI / 多模态 / 插件注入）
  mcp_client.py + mcp_server/tools_server.py   MCP 真工具
  memory.py              长期记忆（mem0 + 本地 Qdrant，数据 .mem0_data/；写入闸门/摘要抽取/异步写入/权重遗忘/容量上限）
  auth.py                JWT 鉴权
  observability.py       trace/span（数据 .traces/）
  resume.py              断点续传事件缓冲
  routing_policy.py      智能选模 + 成本估算（数据 .traces/costs.jsonl）
  sandbox.py             代码沙箱
  rag.py                 RAG 知识库（数据 .rag_data/；句级切分/文件解析/文档片段管理/智谱远端库混合召回）
  vision.py              图片理解（glm-4v-flash）
  scheduler.py           定时任务 + 主动推送总线
  plugins/ + plugins.py  插件市场（声明式 manifest）
  workflows.py           可视化编排（工作流 DAG）
  dataset.py             后训练数据采集底座（raw JSONL / 反馈内嵌上下文 / DPO 偏好对，数据 .data/）
  curate.py              后训练数据治理（脱敏/去重/judge 双过评审分层/四格式导出，.data/curated 与 .data/exports；仅 admin）
  training.py            百炼托管微调对接（版本快照/上传/调优任务/部署/台账，.data/training；仅 admin；Key=BAILIAN_API_KEY）
  store.py               统一存储层（Redis 热缓存 + SQLite episode 事实源（FTS5）+ 内存降级：会话/run 缓冲/任务/设置；MQ 三级 stream≥5.0/pubsub/bus）
  tasks.py               可恢复任务注册表（状态机 + 启动恢复 + 手动继续/放弃）
  a2a.py / a2ui.py       多 Agent 协作 / 生成式 UI
  tests/                 49 个测试
frontend/   对话页（index.html）+ Agent 后台（agents.html）+ 调试系统（debug.html）+ 知识库管理（kb.html）+ Redis 管理（redis.html）+ 数据治理（dataset.html）+ 验证规划（README.md）
docs/       开源调研、特性清单与选型建议
```

## 运行时数据（均已 gitignore）

`backend/.mem0_data/`（记忆）、`.rag_data/`（向量库）、`.traces/`（trace/成本/调度/插件/工作流状态）、`.data/`（后训练采集：raw JSONL/反馈/偏好对）、`backend/logs/`（分级日志）。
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

## 存储与可恢复任务（默认 Redis，降级内存）

**存储分层**（`backend/store.py`，业内标准 cloud-native 做法）：

| 数据 | Redis Key | TTL |
|---|---|---|
| 会话（短期记忆） | `llmwork:thread:{uid}:{tid}` | 7 天 |
| run 事件缓冲（断点续传帧） | `llmwork:run:{run_id}:frames/meta` | meta 24 小时；frames 进行中 24 小时，run 结束（done）后缩短为 6 小时回看窗口 |
| 任务记录 | `llmwork:task:{run_id}` | 7 天 |
| 用户设置 | `llmwork:setting:{uid}` | 30 天 |
| MQ 通知流（Streams） | `llmwork:stream:notify`（消费组 `bridge`，maxlen 2000） | 24 小时 |

- 启动时 PING `redis://127.0.0.1:6379/0`（本机 Redis 8.10.3，easy-envs 编译版）；不可用**自动降级内存**，`/api/health` 的 `store` 字段上报当前后端（redis/memory），`mqMode` 上报 MQ 模式（stream/pubsub/bus）
- **MQ 版本要求（评估线）**：Redis Streams 需**服务端 ≥5.0**（2018-10 发布；XADD/XREADGROUP/消费组/XPENDING/XACK/XINFO 均为 5.0 引入；刻意不用 6.2+ 的 XAUTOCLAIM 以兼容 5.0）。启动自动探测版本：<5.0 降级 Pub/Sub，无 Redis 降级进程内总线，业务与前端零感知
- **跨重启能力**（仅 Redis 后端）：会话消息、run 事件帧、任务记录全部保留——断点续传可在服务重启后凭 runId 回放（帧从 Redis 重建）；MQ 通知也持久化在 Stream（24h），管理页可查真实历史

**任务模型**（`backend/tasks.py`）：

- 同步交互（chat SSE）：客户端断开**不取消执行**（业内标准解耦执行与连接），可凭 runId 续传；进程重启才会遗留 `running` → 启动时标记 `interrupted`
- 异步任务（工作流）：立即返回 taskId，后台执行，进度写任务记录，**完成/失败必发 MQ 事件**（Redis Streams `llmwork:stream:notify`（<5.0 降级 Pub/Sub）→ 桥接线程消费+ack → 进程内 PushBus → `/api/events` SSE → 前端 toast）
- **继续未完成任务由用户决定**：topbar【📋 任务】面板逐个 ▶继续 / ✕放弃；页面"重启后自动继续"开关存 Redis（`PUT /api/settings`）
- **服务端配置**：环境变量 `AUTO_RESUME_TASKS=1` → 启动时自动继续全部遗留任务（优先级高于用户设置）

## 未实现 / 规划中（明确标注，避免误解）

以下能力**当前未实现**，仅作为下一步方向（详细见 `docs/开源调研-特性清单与选型建议.md`）：

- 真实联网搜索工具（现 `web_search` 为模拟返回）
- **后训练数据与模型自进化**（M1 采集底座**已实现**：capture hook + raw JSONL + 👍/👎 反馈 + 双答案对比采集组；M2 治理层**已实现**：脱敏/去重/LLM-as-judge 双过评审分层/用户 opt-out/四格式导出/管理页；M3 百炼托管微调对接层**已实现**：版本快照/上传/调优任务/部署/provider 接入——原智谱 Finetune API 已于 2026-11-16 下线，训练通道切换为阿里云百炼，实操见 [`docs/百炼微调操作指南.md`](docs/百炼微调操作指南.md)；**自训备选路线**（权重归自己，租 GPU 跑 LLaMA-Factory，数据复用同一 M2 导出）：见 [`docs/llamafactory微调操作指南.md`](docs/llamafactory微调操作指南.md)；**未实现**：M3 评测门禁（金标准评测集 + 自动评测脚本，暂用百炼控制台模型评测）、M4 DPO 灰度上线。方案与状态详见 [`docs/后训练数据与模型自进化方案.md`](docs/后训练数据与模型自进化方案.md)）
- Langfuse / OTLP 远程 trace 导出（现落本地 JSONL）
- 任务队列换 Celery / 独立 broker（**MQ 通知已升级为 Redis Streams 消费组**，持久化/积压可查/ack 重投；但后台执行本身仍是进程内 asyncio，多 worker 水平扩展需换真任务队列）
- 换独立 RabbitMQ（当前 Streams 已满足"提示型通知"场景；确有跨服务强可靠消息（计费/邮件/回调）再引入，`store.notify()` 单入口 + 桥接单出口已预留切换缝隙，前端零改动）
- 内置 4 个 Agent 的可视化编辑/删除（现为代码内置，仅自定义 Agent 可视化管理；如需可加"覆盖配置"层）
- Qdrant 换 Server 独立部署模式（现为 local 嵌入式，单进程文件锁，不可双实例同时跑）
- 接入真实 RAGFlow 知识库、语音 TTS 换云端高质量音色
- 当前 trace / 成本 / 调度均为轻量自研实现，生产可无痛换成成熟服务
- **分层记忆的进一步演进**（L0/L1/L2/L3 与混合召回已实现，复用现有栈、未引入外部服务）：**未实现**的部分包括 L2 定时后台自动巩固（现为手动调用 `POST /api/episodes/consolidate`）、L2 主题名的 LLM 生成（现取首条标题/规则归并）、双时态有效期 `valid_from/valid_to`（现仅时效衰减）、以及图/关系检索（Zep/Graphiti 式）；L0 会话热窗口仍为 Redis TTL 7 天（原文 JSONL 已永久归档，热窗口历史如需长期保留可后续评估落 SQLite/对象存储）；引入 TencentDB Agent Memory 等独立记忆中枢仅在项目升级为「多 Agent 团队记忆共享」时才评估
