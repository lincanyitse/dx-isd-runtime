# Agent 意图接入设计

| 项目 | 内容 |
| --- | --- |
| 文档版本 | v1.0（开源收口） |
| 编制日期 | 2026-12-31 |
| 关联文档 | [意图识别项目企划](意图识别项目企划.md)、[数据飞轮设计](数据飞轮设计.md)、[数据管理与数据准备](数据管理与数据准备.md)、[工程与技术规范](工程与技术规范.md)、[模型包与外部接入约定](模型包与外部接入约定.md) |

> 本文定义本项目的核心使用模式：**agent 在外部管理端声明自己的工具 / 意图并准备训练数据，产出的标准模型包下发到 dx-isd 单一程序（或在节点上进程内训练），agent 再调用推理接口得到意图与槽位**。这是「意图识别」能力与 agent 的「工具调用」之间的接入层。
> **边界**：外部管理端是**独立系统（本仓库不含代码；参考契约见 [`contracts/datamanage.openapi.yaml`](../contracts/datamanage.openapi.yaml)）**，dx-isd 单一程序只实现 [`contracts/single-program.openapi.yaml`](../contracts/single-program.openapi.yaml) 中的部署与运行管理接口；两份契约独立 `base_url`，接入约定详见[《模型包与外部接入约定》](模型包与外部接入约定.md)。

## 修订记录

| 版本 | 日期 | 修改人 | 说明 |
| --- | --- | --- | --- |
| v0.1 | 2026-12-31 | — | 初稿 |
| v1.0 | 2026-12-31 | — | 明确外部管理端边界；接口对齐 `single-program.openapi.yaml`；JSON 样本、按 agent 槽位规则、模型包下发与 `tool_map` 优先级 |

---

## 1. 定位

### 1.1 一句话

**dx-isd 是面向 agent 的意图接入层**：agent 在外部管理端声明「我能做什么」（工具 / 意图 / 槽位），并用自己的语料训练（或在外部训练平台训好模型包下发）；线上 agent 把用户输入丢给推理接口，拿回意图（+ 槽位），据此决定调哪个工具、填什么参数。

### 1.2 与通用意图识别的差别

| 维度 | 通用意图识别 | Agent 意图接入（本项目） |
| --- | --- | --- |
| 意图来源 | 业务方统一制定的固定意图表 | **agent 自带**：通过接口注册 / 更新 / 下线 |
| 数据来源 | 平台统一收集、人工标注 | **agent 自带**：接口提交示例（可带槽位标注） |
| 模型训练 | 平台统一训练一个模型 | 平台按 agent（或工具集）训练 / 迭代模型 |
| 推理 | 返回意图 ID | 返回意图 + 槽位 + 置信度 / 决策，**直接可映射到工具调用** |
| 多租户 | 单业务 | 多个 agent 各自独立，互不干扰 |

### 1.3 核心链路

```mermaid
flowchart LR
  subgraph 接入阶段
    A1[agent 注册工具/意图] --> P[(外部管理端<br/>schema / 标签 / 槽位规则 / 示例数据)]
    A2[agent 提交训练数据] --> P
    P -- "标准模型包 .tar.gz 下发<br/>或节点内进程内训练" --> T[模型构建<br/>外部训练平台 / 单一程序 pyo3]
    T --> M[模型版本<br/>按 agent]
  end
  subgraph 在线阶段
    U[用户输入] --> I["dx-isd 单一程序<br/>POST /v1/agents/{id}/predict"]
    I --> O[意图 + 槽位 + 置信度 + 决策 + tool]
    O --> AG[agent 决策<br/>调用哪个工具]
  end
  M --> I
```

---

## 2. 术语（Agent 视角）

| 术语 | 说明 |
| --- | --- |
| **Agent** | 使用本平台的调用方（一个对话机器人、一个工作流、一个助手），有唯一 `agent_id` |
| **Tool（工具）** | agent 可调用的能力，如 `query_order`、`create_refund`；通常对应一个意图，映射随模型包走（`tool_map.json` / `labels.json` 的 `tool` / `manifest.json.tool_map`） |
| **Intent（意图）** | agent 声明的意图标签，可由 agent 自定义 ID；模型只做意图分类 |
| **Slot（槽位）** | 意图的参数（如 `order_id`、`amount`）；当前由按 agent 配置的正则/内置类型规则抽取，不是模型序列标注 |
| **Sample（示例）** | agent 提交的一条训练数据：文本 + 意图标签（节点本地训练接口为 `text` + `label`） |
| **Model（模型）** | 为 agent 训练并发布的意图分类模型，带版本，以标准 `.tar.gz` 模型包形式下发 |
| **Tool Binding** | 意图 → 工具 / 参数的映射，由模型包携带并在 `predict` 响应中返回 `tool` |

---

## 3. Agent 接入流程（全生命周期）

### 3.1 生命周期

```
注册 agent ──▶ 声明能力（工具 / 意图 / 槽位）──▶ 提交示例数据 ──▶ 触发训练
    ▲                                                        │
    │                                                        ▼
    └────── 推理调用 ◀── 获取模型版本 ◀── 评估达标 ◀── 训练完成（异步）
```

| 阶段 | 调用方动作 | 承接方动作 | 产出 |
| --- | --- | --- | --- |
| 1. 注册 | `POST /v1/agents` | 外部管理端创建 agent 空间、分配凭证 | `agent_id` + 凭证 |
| 2. 声明能力 | `PUT /v1/agents/{id}/schema`（工具、意图、槽位定义） | 外部管理端校验、版本化；同步标签与槽位规则到节点：`PUT /v1/agents/{id}/labels`、`PUT /v1/agents/{id}/slots`（或由模型包携带 `slots.json`） | `schema_version` |
| 3. 提交数据 | `POST /v1/agents/{id}/samples`（外部管理端 NDJSON 候选池） | 外部管理端校验入库；如需节点本地训练，节点侧 `POST /v1/agents/{id}/samples` 为 JSON `{"samples":[{"text":"...","label":"..."}]}` | 接收结果 |
| 4. 产模 | 外部训练平台训好模型包，或触发节点内训练 | 外部管理端经 `POST /v1/agents/{id}/models` 下发 `.tar.gz`（本机目录 / URL+sha256 / 上传），或 `POST /v1/agents/{id}/training-runs` 触发 pyo3 进程内训练并轮询 `GET /v1/training-runs/{run_id}` | `model_version`、指标 |
| 5. 生效 | `POST /v1/agents/{id}/models/{version}/activate`（导入时 `activate=false` 则手动激活） | dx-isd 单一程序先加载+预热再原子替换 active | `active_model_version` |
| 6. 在线推理 | `POST /v1/agents/{id}/predict` | 单一程序 ONNX 意图推理 + 正则槽位抽取 + `tool` 解析 | 见 §3.6 |
| 7. 反馈 | `POST /v1/feedback`（外部管理端） | 回流候选池，进入数据飞轮 | 样本状态 |

> 默认**按 agent 隔离**：标签、槽位规则、本地样本、模型、版本均以 `agent_id` 为边界；跨 agent 不共享数据。

### 3.2 声明能力（Schema）

agent 用一份 JSON 描述自己的工具 / 意图 / 槽位，外部管理端据此建立标签体系并下发到推理节点：

```json
{
  "schema_version": "v1",
  "tools": [
    {"name": "query_order", "description": "查询订单状态"},
    {"name": "create_refund", "description": "发起退款申请"}
  ],
  "intents": [
    {"id": "order.query", "name": "查询订单", "tool": "query_order"},
    {"id": "order.refund", "name": "申请退款", "tool": "create_refund"},
    {"id": "fallback.unknown", "name": "未知意图", "tool": null}
  ],
  "slots": [
    {"id": "order_id", "name": "订单号", "type": "string"},
    {"id": "amount", "name": "金额", "type": "number"}
  ],
  "multi_intent": false
}
```

约束：

- `intent.id` 在 agent 内唯一；建议沿用命名规范 `领域.动作_对象`。
- 每个意图最多绑定一个工具；`fallback.*` 不绑定工具（`tool` 为 `null`）。
- 槽位声明用于外部管理端治理；推理节点实际抽取规则由 `PUT /v1/agents/{id}/slots` 或模型包内 `slots.json` 提供（内置名 `phone`/`url`/`order_id`/`amount` 或 Rust regex），未配置时 `predict` 返回 `slots: []`。
- schema 有版本；修改 schema 不影响已发布模型，新版本需重新训练验证。
- `multi_intent` 默认 `false`（单意图）；设为 `true` 或请求带 `"multi_intent": true` 时 `predict` 返回 `intents` 数组（当前实现为单标签 softmax 取多个高分候选，见 3.6）。

**样本的意图标注**：外部管理端候选池可按自身 schema 校验；下发到单一程序节点本地训练时，样本格式为 `{"text": "..."}` + `{"label": "..."}`（单标签），标签顺序由 `PUT /v1/agents/{id}/labels` 或 `training-runs.labels` 给出。

### 3.3 提交训练数据（Samples）

**外部管理端候选池**（`contracts/datamanage.openapi.yaml`，NDJSON，独立系统实现；示例表达）：

```http
POST /v1/agents/{agent_id}/samples
Content-Type: application/x-ndjson

{"text": "我想查一下订单 20261231001234", "intent": "order.query", "slots": [{"slot": "order_id", "start": 11, "end": 25}]}
{"text": "昨天买的想退掉", "intent": "order.refund", "slots": []}
```

**dx-isd 单一程序本地训练样本**（`contracts/single-program.openapi.yaml`，**JSON，不是 NDJSON**）：

```http
POST /v1/agents/{agent_id}/samples
Content-Type: application/json

{
  "samples": [
    {"text": "我想查一下订单 20261231001234", "label": "order.query"},
    {"text": "昨天买的想退掉", "label": "order.refund"}
  ]
}
```

追加写入 `<data_root>/agents/<id>/samples.jsonl`，返回 `{"accepted": 2, "path": "..."}`；供后续不带 `samples` 字段的本地训练使用。校验：文本非空、标签非空。

> 两个 `/v1/agents/{id}/samples` 分属不同 `base_url`，语义与载荷格式不同，切勿混用。

### 3.4 触发训练（Training Run）

节点内进程内训练（可选；需 Python 3.12 + torch/transformers 环境，否则 `503 TRAINER_UNAVAILABLE`）：

```http
POST /v1/agents/{agent_id}/training-runs
Content-Type: application/json

{
  "notes": "首次训练",
  "epochs": 2,
  "batch_size": 16,
  "base_model": "bert-base-chinese",
  "tool_map": {"order.refund": "create_refund"}
}
```

- 请求体可选字段：`notes`、`samples`（直接提供则覆盖本地 `samples.jsonl`）、`labels`（缺省读取 `PUT .../labels` 写入的 `labels.json`）、`epochs`（默认 2）、`batch_size`（默认 16）、`base_model`（默认 `bert-base-chinese`）、`tool_map`（导出写入 `tool_map.json`）。样本为空返回 `400`。
- 通过 pyo3 在本进程内异步训练、评估并导出 ONNX，`202` 返回 `TrainingRun`：`run_id`、`agent_id`、`status`（`queued`/`running`/`succeeded`/`failed`）、`model_version`、`metrics`、`error`、`created_at`、`updated_at`；成功后自动加载并切换为 active。
- 轮询 `GET /v1/training-runs/{run_id}` 到 `succeeded`；`GET /v1/agents/{id}/training-runs` 返回 `{"items": [...]}`。
- 若训练在外部平台完成，则直接走 §3.5 的标准模型包下发，无需调用本接口。

### 3.5 模型与发布（外部管理端治理 + 单一程序运行）

模型生命周期的**审批与登记由外部管理端**统一按 agent 维度管理（参考 `contracts/datamanage.openapi.yaml`），**实际导入、热切换与回滚在 dx-isd 单一程序执行**（`contracts/single-program.openapi.yaml`）：

| 操作 | 说明 | 接口（单一程序） |
| --- | --- | --- |
| 下发 / 登记 | 外部训练平台产出标准模型包 `.tar.gz`（`model.onnx`、`tokenizer.json`、`labels.json`、`manifest.json`，可选 `model.onnx.data`、`tool_map.json`、`slots.json`、`preprocess.json`）；支持本机目录、URL+sha256、上传 `.tar.gz` | `POST /v1/agents/{id}/models`（`activate=false` 时仅登记，返回 201、`status: deprecated`） |
| 查看 | 节点侧列出版本及当前 active；外部管理端维护详情 / 对比 / 归档 | `GET /v1/agents/{id}/models`（`{items, active_model_version}`） |
| 生效 / 灰度 | 外部管理端按 `canary_steps` 分批调用节点激活；节点先加载+预热再原子替换 active | `POST /v1/agents/{id}/models/{version}/activate` |
| 分发 | 从节点 A 拉取模型包再推送到节点 B | `GET /v1/agents/{id}/models/{version}/package` → `POST /v1/agents/{id}/models` |
| 回滚 | 切回 `previous_version` | `POST /v1/agents/{id}/models/{version}/activate`（旧版本） |
| 恢复 | 重启时从 `data/agents/*/models.json` 自动恢复各 agent 的 active 模型 | 自动（无需接口） |

- 模型元数据：`version`、`model_dir`、`status`（`active` | `deprecated`）、`metrics`、`created_at`；业务侧的 `schema_version`、`dataset_version`、发布状态与审计由外部管理端维护。
- 每 agent 至多一个 `active`；`deprecated` 表示已导入未激活或已被新版本取代。
- 完整 HTTP 调用示例见[《模型包与外部接入约定》](模型包与外部接入约定.md)。

### 3.6 在线推理

agent 在线上把用户输入发给推理接口，拿到意图、槽位、置信度与决策：

```http
POST /v1/agents/{agent_id}/predict
{"text": "帮我退掉订单 20261231001234", "top_k": 3}
```

```json
{
  "intent": "order.refund",
  "confidence": 0.93,
  "candidates": [
    {"intent": "order.refund", "score": 0.93},
    {"intent": "order.query", "score": 0.04}
  ],
  "slots": [
    {"slot": "order_id", "text": "20261231001234", "start": 10, "end": 24}
  ],
  "decision": "accept",
  "tool": "create_refund",
  "model_version": "agent-7f3a-2026.12.1",
  "request_id": "req-7f3a9c"
}
```

- `decision` 同通用约定：`accept` / `clarify` / `fallback`；`fallback` 或 `clarify` 时 agent 自行决定兜底（转人工、追问、不调用工具）。
- `tool` 为意图绑定的工具名（字符串或 `null`；`fallback.*` 为 `null`），来源优先级：`tool_map.json` > `labels.json` 各项 `tool` > `manifest.json.tool_map` > 回退（非 `fallback.` 的 intent 把 `.` 换成 `_`，如 `weather.query` → `weather_query`）。
- 槽位 `start` / `end` 为原文的字符偏移，`text` 为原文片段，便于 agent 直接取值；来自按 agent 配置的正则/内置类型规则，**未配置时返回空数组**。
- 模型未就绪 / 无生效版本时返回 `503 MODEL_NOT_READY`。

**多意图（multi-intent）**

一条输入可能同时包含多个意图，例如「帮我查一下订单，然后退款」。默认**单意图**（兼容旧调用）；agent 可在 schema 中声明 `multi_intent: true`，或在请求里带 `"multi_intent": true` 开启：

```http
POST /v1/agents/{agent_id}/predict
{"text": "查一下订单 20261231001234，然后帮我退款", "multi_intent": true, "top_k": 3}
```

```json
{
  "intent": "order.query",
  "confidence": 0.88,
  "intents": [
    {"intent": "order.query", "confidence": 0.88, "tool": "query_order"},
    {"intent": "order.refund", "confidence": 0.76, "tool": "create_refund"}
  ],
  "candidates": [
    {"intent": "order.query", "score": 0.88},
    {"intent": "order.refund", "score": 0.76}
  ],
  "slots": [
    {"slot": "order_id", "text": "20261231001234", "start": 4, "end": 18}
  ],
  "decision": "accept",
  "model_version": "agent-7f3a-2026.12.1"
}
```

| 规则 | 说明 |
| --- | --- |
| 返回条件 | 多意图开启且 ≥ 2 个意图的置信度 ≥ 阈值时返回 `intents` 数组（按置信度降序） |
| 兼容字段 | `intent` / `confidence` 恒为 Top-1，与 `intents[0]` 一致；`candidates` 始终给出 Top-K 概率 |
| 阈值 | 每类独立阈值（可配），或统一阈值 `multi_threshold`（默认同 `accept_threshold`） |
| 槽位 | `slots` 为整句按 agent 正则规则抽取的槽位，不按意图拆分；agent 按工具需要取用；未配置时为空数组 |
| 训练 | 多意图样本在提交时用 `intents: ["order.query", "order.refund"]` 多标签标注（与 `intent` 互斥，二者其一） |
| 决策 | `decision` 枚举不变（`accept`/`clarify`/`fallback`）；`intents` 长度 > 1 即表示多意图命中 |

**置信度（confidence）**

- 响应里的 `confidence` 就是**本次预测的置信度**：`0.93` 表示模型认为该意图有 93% 的把握。
- `candidates[].score` 是 Top-K 各意图的概率分布，合计为 1；`confidence` 即 Top-1 的 `score`。
- 置信度需经温度校准（Temperature Scaling），保证「0.9 置信度 ≈ 90% 正确」；校准误差 ECE 随模型版本记录。
- agent 用置信度与 `decision` 决定行为：`accept` 直接调用工具；`clarify` / `fallback` 时追问、转人工或不调用工具。阈值由 agent 侧或平台配置决定。

### 3.7 分段与多意图：一句话多意图 / 多句话多意图

实际对话中会出现两种复杂输入，需要明确处理规则：

| 形态 | 示例 | 含义 |
| --- | --- | --- |
| **一句话多意图** | 「查一下订单 123 然后帮我退款」 | 单个句子内有多个意图动作（可能是组合请求 / 连动） |
| **多句话多意图** | 「我想退掉昨天买的鞋。顺便把收货地址改一下。」 | 一次请求包含多句话，每句一个意图（可能有 0–1 个） |

**处理规则（默认两级）**

1. **分句**：按标点（。！？；换行等）把输入切成句子，保留每句的字符偏移。
2. **逐句识别**：对每句分别做意图 + 槽位识别（单句内可再叠加 `multi_intent` 多标签）。
3. **汇总**：返回 `segments` 数组，每段含 `text`、`intent`（或 `intents`）、`confidence`、`slots`、`decision`；顶层 `intent`/`confidence` 仍为全局 Top-1，兼容旧调用。

```http
POST /v1/agents/{agent_id}/predict
{"text": "我想退掉昨天买的鞋。顺便把收货地址改一下。", "multi_segment": true, "top_k": 3}
```

```json
{
  "intent": "order.refund",
  "confidence": 0.91,
  "segments": [
    {
      "text": "我想退掉昨天买的鞋。",
      "start": 0,
      "end": 10,
      "intent": "order.refund",
      "confidence": 0.91,
      "intents": [{"intent": "order.refund", "confidence": 0.91, "tool": "create_refund"}],
      "slots": [],
      "decision": "accept"
    },
    {
      "text": "顺便把收货地址改一下。",
      "start": 10,
      "end": 21,
      "intent": "account.update_address",
      "confidence": 0.87,
      "intents": [{"intent": "account.update_address", "confidence": 0.87, "tool": "update_address"}],
      "slots": [],
      "decision": "accept"
    }
  ],
  "decision": "accept",
  "model_version": "agent-7f3a-2026.12.1"
}
```

| 规则 | 说明 |
| --- | --- |
| 开启方式 | schema `multi_segment: true` 或请求字段 `"multi_segment": true`；默认关闭（整段当一句处理） |
| 分句 | 按 `。！？；\n` 等切分，保留每句 `start`/`end` 字符偏移（原文坐标） |
| 空句 | 纯标点 / 空白段丢弃，不产生 segment |
| 合并 | 若分句后相邻句被判定为同一意图且非多意图开关，可合并为一个 segment（可配） |
| 与多意图叠加 | 每段可启用 `multi_intent`，段内返回 `intents` 数组；不开启时每段单意图 |
| 决策 | 顶层 `decision` 为各段决策的汇总（任一段 `fallback` → 顶层 `fallback`；全 `accept` → `accept`） |
| 槽位 | `slots` 为各段内槽位（坐标仍映射回原文偏移） |
| 训练样本 | 多句样本提交时用 `segments` 标注：`[{"text": "...", "intent": "..."}, ...]`，或 `multi_segment` 关闭时整句单意图 |

**处理顺序与优先级（确定性规则）**

> 结论：**单句单意图不是「路由优先级更高」，而是默认模式 / 快路径**。开关开启时，分段与多意图一定生效；判定顺序是固定的，不靠猜测。

**优先级（从高到低，冲突时高者胜）**

| 层级 | 来源 | 说明 |
| --- | --- | --- |
| 1 | 请求显式字段 `multi_segment` / `multi_intent` / `mode` | 单次调用最高优先级；显式 `false` 可关闭 schema 里开启的开关 |
| 2 | agent schema 配置 | agent 默认行为（`multi_segment` / `multi_intent`） |
| 3 | 平台默认 | 单句单意图（`false`），兼容旧调用 |
| 4 | LLM 升级（可选） | 只在前三步确定模式后、模型结果低置信 / 复合信号时触发；不覆盖显式设置 |

**固定处理管线（不可乱序）**

```
1 入口校验（空文本 / 超长）
2 确定模式：请求字段 > schema > 默认（单句单意图）
3 分句：仅 multi_segment=true 时按标点切句；否则整段视为一句（快路径）
4 逐句识别：每句做意图 + 槽位；该句 multi_intent=true 时用多标签头
5 决策：阈值 / margin → accept / clarify / fallback
6 升级：低置信或复合信号（多句、连接词「然后/顺便/再」、低 margin）→ LLM 结构化输出（可选）
7 汇总：单句单意图 → intent/confidence；多意图 → intents[]；多句 → segments[]（每段可含 intents[]）
```

**三条顺序约定**

1. **结构先于语义**：先分句（结构），再判断句内是否多意图（语义）。多句多意图 = 先 `segments`，再每段 `intents`。
2. **单句单意图是默认档，不含优先级**：开关没开时，即便输入是多句也整段按一句处理（可能落到 `clarify` / `fallback`），不会自动变多意图；要自动判定需显式启用 `mode: "auto"`（可选：平台检测多句 / 连接词后自动升级，等同于动态打开 `multi_segment` / `multi_intent`）。
3. **LLM 永远在模型路径之后**：LLM 是升级 / 兜底，不抢在模型前面；唯一例外是 agent 在 schema 中显式声明 `llm_primary: true`（冷启动策略），此时 LLM 优先，配置后生效。

**开关组合 → 输出**（请求字段 `true` / schema 开启均按开启处理；`auto` 为可选）

| multi_segment | multi_intent | 典型输入 | 输出 |
| --- | --- | --- | --- |
| false | false | 「我想退款」 | `intent` + `confidence`（默认快路径） |
| false | true | 「查订单并退款」 | `intent` + `intents[]`（单句多标签） |
| true | false | 「退掉鞋子。顺便改地址。」 | `segments[]`，每段单 `intent` |
| true | true | 多句且每句可能多意图 | `segments[]`，每段 `intents[]` |
| auto | auto | 任意 | 平台检测多句 / 复合 → 自动升级；否则走快路径 |

**何时启用 LLM（复杂意图处理）**

小模型（BERT 类）适合「一句一意图 + 短槽位」的高频场景；以下复杂情况可路由到 LLM 处理（可选能力，不默认开启）：

| 场景 | 说明 | 处理方式 |
| --- | --- | --- |
| 多句 / 复合请求 | 一句话里多个动作、条件、指代 | LLM 做分句 + 每段意图 + 槽位抽取，输出结构化 JSON |
| 意图体系复杂 | 几十个意图、边界细微、含否定 / 条件 | LLM few-shot 或 LLM 辅助生成训练数据 |
| 长尾 / 新话术 | 小模型低置信、样本外表达 | LLM 兜底仲裁或直接识别，结果写回训练样本 |
| 需要推理的请求 | 「帮我看看能不能退」「先查再退」 | LLM 判断组合意图与依赖顺序 |
| 少样本新 agent | 冷启动样本不足 | LLM 零 / 少样本先跑通，积累数据后再训小模型 |

**LLM 路由策略**（建议）

```
输入 → [2-5] 模式确定与模型识别（快路径 / 分段 / 多意图）
  ├─ accept 且无复合信号 → 直接返回
  └─ 低置信 / 含连接词（然后、顺便、再、并且…） / 多句 / 明确要求复杂处理
        → [6] LLM 结构化输出（意图 + 槽位 + 分段）→ 校验 JSON Schema
        → 规则层按优先级第 1-3 层决定是否采纳；结果写回样本，供后续训练
```

> LLM 只负责「升级判定与结果产出」；是否启用始终受 §3.7 的优先级表约束（`llm_primary: true` 例外）。

- LLM 输出必须用**结构化输出**（JSON Schema 约束）并校验字段合法性；`confidence` 可由 LLM 给出或由阈值判定替换。
- LLM 结果标注为 `source: "llm"`，与模型结果分开统计；低置信 / 被纠正的 LLM 结果进入数据飞轮候选池。
- 成本与延迟：LLM 路径延迟更高（数百 ms 到秒级），建议只用于复杂输入或兜底，不作为默认路径。
- 参考选型：高并发在线兜底可用轻量模型（如 Claude Haiku 5.5），离线复杂分析 / 数据合成可用更强模型（如 Claude Opus 5.6）；具体以接入方可用模型与合规要求为准。

### 3.8 反馈（可选）

agent 在用户纠正 / 人工改判 / 工具执行失败时回传外部管理端，进入飞轮候选池：

```http
POST /v1/feedback
{"request_id": "req-7f3a9c", "correct_intent": "order.query", "correct_slots": [...], "source": "tool_failure"}
```

---

## 4. 多 Agent 管理

| 能力 | 说明 |
| --- | --- |
| 隔离 | 每个 agent 独立标签、槽位规则、本地样本、模型、版本；推理按 `agent_id` 路由 |
| 配额 | 每 agent 的样本数、训练次数、QPS 配额由外部管理端 / 网关治理 |
| 共享（可选） | 平台预置通用意图 / 槽位库，agent 可引用作为初始 schema，但训练数据不跨 agent 共享 |
| 生命周期 | agent 停用 / 删除：模型下线、数据按保留期处理 |
| 鉴权 | 单一程序默认无内置 API 鉴权；须置于内网 / 网关之后，由网关或外部管理端体系负责鉴权与限流 |

---

## 5. 职责映射

| 能力 | 承接方 | 说明 |
| --- | --- | --- |
| Agent / Schema / 样本 / 数据集版本 / 模型版本 / 发布记录 / 审计 | **外部管理端（独立系统，本仓库不含代码）** | 参考 `contracts/datamanage.openapi.yaml`；通过 HTTP 调单一程序下发 / 激活模型、拉取模型包，不感知其内部实现 |
| 训练（意图分类） | **单一程序内 Python（pyo3，可选）或外部训练平台** | 节点内经 `POST /v1/agents/{id}/training-runs` 异步训练并导出 ONNX；无训练环境返回 `503 TRAINER_UNAVAILABLE` |
| 在线推理（按 agent 版本） | **dx-isd 单一程序（Rust + ONNX Runtime）** | 按 agent 加载 active 模型、预处理、意图推理、Top-K、正则槽位抽取、阈值决策、`tool` 解析 |
| 槽位规则 | **按 agent 配置（外部管理端下发）** | `PUT /v1/agents/{id}/slots` 或模型包 `slots.json`；未配置返回空数组 |

**外部管理端如何对接单一程序**（只走 `contracts/single-program.openapi.yaml` 的 HTTP 接口，不感知内部 pyo3 / Python）：

| 方向 | 接口 | 用途 |
| --- | --- | --- |
| 外部管理端 → 单一程序 | `PUT /v1/agents/{id}/labels`、`PUT /v1/agents/{id}/slots` | 下发本地标签表与槽位规则 |
| | `POST /v1/agents/{id}/samples` | 追加本地训练样本（JSON，可选） |
| | `POST /v1/agents/{id}/training-runs`、`GET /v1/training-runs/{run_id}`、`GET /v1/agents/{id}/training-runs` | 可选进程内训练与状态轮询 |
| | `POST /v1/agents/{id}/models` | 下发模型包（本机目录 / URL+sha256 / 上传 `.tar.gz`），`activate=false` 仅登记 |
| | `POST /v1/agents/{id}/models/{version}/activate` | 切换生效模型版本 / 回滚 |
| | `POST /v1/config` | 阈值热更新（`accept_threshold` / `margin_threshold`） |
| | `GET /healthz`、`GET /metrics` | 健康检查、指标抓取 |
| 外部管理端 ← 单一程序 | `GET /v1/agents/{id}/models`、`GET /v1/agents/{id}/models/{version}/package` | 查询版本、下载 `.tar.gz` 模型包（归档 / 多节点分发） |

> 边界：外部管理端**不**调 Python、**不**直接读写模型目录；一切训练 / 推理能力都通过单一程序的 HTTP 接口完成。单一程序内部再决定用 pyo3 调 Python 训练，还是用 Rust ONNX 推理——外部管理端无感知。

### 5.1 与现有飞轮的关系

- **接入阶段**（agent 提交数据 / 触发训练）替代了飞轮里「外部业务被动产生数据」的入口：agent 主动提供 schema 与样本，是数据的主要来源。
- **在线阶段**（agent 调用推理）产生的请求日志、反馈仍进入候选池，走既有飞轮闭环（低置信 / 纠正 / 抽样 → 标注 → 再训练）。
- 外部管理端的数据模型在既有 Sample / DatasetVersion / ModelVersion 基础上增加 `agent_id` 维度（详见《数据管理与数据准备》）。

---

## 6. 数据与指标

### 6.1 每个 agent 的效果指标

| 指标 | 说明 |
| --- | --- |
| 意图 Macro-F1 / Accuracy | 意图识别质量 |
| 槽位 F1（严格匹配） | 槽位边界 + 类型正确 |
| 联合准确率 | 意图与全部槽位同时正确 |
| 未知 / 兜底占比 | 低置信或 fallback 的比例 |
| 样本覆盖 | 每个意图的有效样本数、槽位覆盖 |
| 工具调用成功率（agent 回传） | 线上效果 |

### 6.2 训练就绪度

触发训练前检查（「数据是否够」）：

- 每个意图 ≥ 20 条（建议 ≥ 50）有效样本；
- 槽位标注的样本占比、每个槽位的出现次数；
- 正负样本均衡度提示；
- 不满足时允许训练但在结果中给出 `readiness_warnings`。

---

## 7. 接口一览（Agent 视角）

**外部管理端参考接口**（`contracts/datamanage.openapi.yaml`，独立系统实现，独立 `base_url`）：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `POST` | `/v1/agents` | 注册 agent |
| `GET` | `/v1/agents/{id}` | 查看 agent 信息与当前模型版本 |
| `PUT` | `/v1/agents/{id}/schema` | 声明 / 更新工具、意图、槽位 |
| `POST` | `/v1/agents/{id}/samples` | 提交示例数据（批量 NDJSON，候选池） |
| `POST` | `/v1/feedback` | 回传纠正（进入飞轮） |
| `POST` | `/v1/models`、`POST /v1/releases` 等 | 模型版本与发布审批 |

**dx-isd 单一程序实现接口**（`contracts/single-program.openapi.yaml`，共 12 个路径 / 14 个方法绑定）：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/healthz`、`/metrics` | 健康检查、Prometheus 指标 |
| `POST` | `/v1/config` | 热更新 `accept_threshold` / `margin_threshold` |
| `PUT` | `/v1/agents/{id}/labels` | 设置该 agent 本地标签表 |
| `GET` / `PUT` | `/v1/agents/{id}/slots` | 查询 / 设置该 agent 槽位规则 |
| `POST` | `/v1/agents/{id}/samples` | 追加本地训练样本（JSON，非 NDJSON） |
| `POST` / `GET` | `/v1/agents/{id}/training-runs` | 触发进程内训练（202）/ 查询训练运行列表 |
| `GET` | `/v1/training-runs/{run_id}` | 查询训练状态与指标 |
| `GET` / `POST` | `/v1/agents/{id}/models` | 列出版本 / 导入模型（本机目录、URL、上传 `.tar.gz`） |
| `POST` | `/v1/agents/{id}/models/{version}/activate` | 热切换 / 回滚到指定版本 |
| `GET` | `/v1/agents/{id}/models/{version}/package` | 下载 `.tar.gz` 模型包 |
| `POST` | `/v1/agents/{id}/predict` | 在线推理（意图 + 槽位 + 决策 + tool） |

> 字段级契约见 `contracts/single-program.openapi.yaml`（本程序）与 `contracts/datamanage.openapi.yaml`（外部参考）；对接流程见[《模型包与外部接入约定》](模型包与外部接入约定.md)。错误体统一为 `{"code","message","request_id"}`。

---

## 8. 典型交互时序

```mermaid
sequenceDiagram
  participant Agent as Agent（业务侧）
  participant DM as 外部管理端（独立系统）
  participant PROG as dx-isd 单一程序（Rust + 可选 pyo3 Python）

  Agent->>DM: POST /v1/agents（注册）
  DM-->>Agent: agent_id + 凭证
  Agent->>DM: PUT /v1/agents/{id}/schema（工具/意图/槽位）
  Agent->>DM: POST /v1/agents/{id}/samples（批量示例，NDJSON）
  DM-->>Agent: accepted/rejected

  alt 外部训练平台产模
    DM->>PROG: POST /v1/agents/{id}/models（下发 .tar.gz / URL+sha256 / model_dir）
    DM->>PROG: POST /v1/agents/{id}/models/{v}/activate（灰度 / 生效）
  else 节点内进程内训练
    DM->>PROG: PUT /v1/agents/{id}/labels + PUT /v1/agents/{id}/slots
    DM->>PROG: POST /v1/agents/{id}/samples（JSON）+ POST /v1/agents/{id}/training-runs
    PROG->>PROG: pyo3 调 Python：训练 → 评估 → 导出 ONNX → 自动激活
    DM->>PROG: GET /v1/training-runs/{run_id}（轮询到 succeeded）
  end

  Agent->>PROG: POST /v1/agents/{id}/predict
  PROG-->>Agent: intent + slots + decision + tool
  DM->>PROG: GET /v1/agents/{id}/models/{v}/package（归档 / 多节点分发，可选）
  Agent->>DM: POST /v1/feedback（可选）
```

---

## 9. 风险与约束

| 风险 | 说明 | 应对 |
| --- | --- | --- |
| 每 agent 数据量小 | 单 agent 样本少，模型效果不稳 | 设定最小样本门槛；小样本用少样本 / 预训练基座；共享预置意图库 |
| Schema 频繁变更 | 意图 / 槽位变化导致模型失效 | schema 版本化；变更后重新训练；生效模型与 schema 版本绑定 |
| 训练排队与成本 | 多 agent 同时训练 | 任务队列 + 配额；小模型 / 量化推理 |
| 多租户隔离 | 数据与模型串用 | 按 `agent_id` 隔离存储、训练、路由；由外部网关 / 管理端负责鉴权 |
| 槽位规则配置质量 | 正则过宽 / 漏配 | 按 agent 配置并测试正则规则；未配置时返回空 `slots`，不影响意图识别 |
| 推理路由复杂度 | 多模型加载内存 | 按 agent 生效版本懒加载；模型体积控制（包 ≤ 2GB，解压 ≤ 4GB） |

---

## 10. 待确认事项

1. Agent 是否允许引用平台预置意图 / 槽位库（共享 schema）？
2. 单 agent 的最小样本量与训练频率限制？
3. 训练触发是同步等待还是纯异步（默认异步 + 轮询 / 回调）？
4. 是否需要按 agent 的独立推理端点（域名 / 路由）与配额？
5. 训练完成后自动生效还是必须人工 `activate`（建议人工，避免未验收模型直接上线）？
6. 反馈接口的 `source` 枚举是否需要扩展（如 `tool_failure`、`user_correction`、`agent_relabel`）？
