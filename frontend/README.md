# frontend — 交互式能力验证目录

本目录是**独立的前端验证沙盒**，用于在写任何后端之前，先把"全能助理"的对话框交互体验用 Mock 数据跑通、评审并定稿。

> 当前状态：**验证页面已实现**（`index.html`，零依赖单文件）。下方能力清单与候选栈作为验证依据保留。
> 页面经本地后端 `http://127.0.0.1:8000` 消费真实 AG-UI SSE 事件，非 Mock；实测见工程根 README。

---

## 为什么单独建这个目录

- **验证优先**：对话式 Agent 的难点一半在前端交互（流式渲染、工具卡片、确认卡片、会话切换）。先用 Mock SSE 把这些验证清楚，能避免后端做完才发现交互不对。
- **解耦协议**：前端只认 **AG-UI 1.0** 事件契约。这里的验证结果就是前后端接口冻结的依据，后端可独立替换为任意 Agent 框架。
- **技术选型 A/B**：同一批 Mock 事件，分别用 assistant-ui 与 Ant Design X 各搭一版，对比后定最终栈。

---

## 要验证的能力清单（S0 阶段）

| # | 验证项 | Mock 数据要求 | 通过标准 |
|---|---|---|---|
| 1 | 逐字流式输出 | SSE `TEXT_MESSAGE_CONTENT` 事件分片 | 打字机效果平滑，无闪烁/乱序 |
| 2 | Markdown 流式渲染 | 含代码块、表格、LaTeX、Mermaid 的片段分多次到达 | 半截 Markdown 不崩、不跳版；代码高亮正确 |
| 3 | 意图/路由可见性 | 自定义事件携带"已路由到 X Agent" | 前端能显示当前是哪个 Agent 在服务 |
| 4 | 工具调用展示 | `TOOL_CALL_START/ARGS/END` + `TOOL_CALL_RESULT` | 工具执行过程可视化，结果可折叠 |
| 5 | 人工确认卡片 | AG-UI 中断/审批事件 | 弹出确认卡，用户批准/拒绝后流程继续/终止 |
| 6 | 思考步骤展示 | 推理/步骤事件（非原始 CoT） | 可折叠的"正在思考"，不暴露原始思维链 |
| 7 | 会话列表与切换 | 多 thread 数据 | 多轮会话可创建、切换、归档、历史加载 |
| 8 | 断线续传 | 携带 last event index 重连 | 刷新/断网后从断点续传，不重复渲染 |
| 9 | 消息分支/重新生成 | 同 thread 多 run | 可编辑用户消息、重新生成、切换分支 |
| 10 | 生成式 UI 卡片 | A2UI 声明式组件树事件 | 受控渲染图表/表格卡片，前端校验挂载 |
| 11 | 附件与多模态 | 图片/文件上传事件 | 附件预览、随消息发送 |
| 12 | 主题与响应式 | — | 深色主题（与 IDE 一致）、桌面/移动自适应 |

---

## 候选技术栈（待 A/B 后定稿）

| 方案 | 组成 | 优势 | 注意 |
|---|---|---|---|
| **A（推荐）** | Vite + React + TypeScript + assistant-ui + Tailwind | runtime 抽象完整，原生适配 AI SDK/LangGraph/AG-UI，多平台 | 生态偏 React |
| **B** | Vite + React + Ant Design X (`@ant-design/x` + `x-markdown` + `x-card`) | 中文生态、流式 Markdown 引擎轻量（<40kB）、A2UI 卡片、安全（无 dangerouslySetInnerHTML） | 与 Antd 体系绑定 |
| **C** | CopilotKit + AG-UI Dojo 参考实现 | 协议发起方，集成最全 | 深度绑定 CopilotKit |

**协议层**：三套方案统一用 **AG-UI 1.0 over SSE**（`text/event-stream`），Mock 服务发出标准类型化事件，保证验证结果可直接对接后端。

---

## 建议目录结构（后续实现时填入）

```
frontend/
├── README.md                 # 本文件：验证规划与选型依据
├── mock/                     # Mock SSE 事件流（按场景组织）
│   ├── scenarios/            #   流式/工具/确认/续传/多Agent 等场景
│   └── event-fixtures/       #   AG-UI 事件样本（JSON Schema 校验）
├── src/
│   ├── components/           # 对话框、消息、工具卡片、确认卡、会话列表
│   ├── runtime/              # AG-UI 事件 → UI 状态适配层
│   └── themes/               # 深色主题 token
└── docs/                     # 交互评审记录、截图、定稿结论
```

---

## 与后端约定的接口契约（预览）

前端发送：`POST` 一个 `RunAgentInput`（threadId、runId、messages、tools、state）。
后端返回：SSE 事件流，遵循 AG-UI 1.0 的 8 大类 31 种事件，至少覆盖：

- `RUN_STARTED` / `RUN_FINISHED` / `RUN_ERROR`
- `TEXT_MESSAGE_START` / `TEXT_MESSAGE_CONTENT` / `TEXT_MESSAGE_END`
- `TOOL_CALL_START` / `TOOL_CALL_ARGS` / `TOOL_CALL_END` / `TOOL_CALL_RESULT`
- `STATE_SNAPSHOT` / `STATE_DELTA`（Agent 状态、当前路由、思考步骤）
- 中断与恢复事件（人工确认）
- `CUSTOM`（意图路由结果、成本/token 统计等自定义事件）

> 详细规范见 `docs/开源调研-特性清单与选型建议.md` 第 3.3 节与 AG-UI 1.0 官方 Schema。
