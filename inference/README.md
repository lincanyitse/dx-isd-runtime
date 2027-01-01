# inference — 在线推理与运行时管理（Rust）

Rust 侧负责 HTTP 服务、ONNX Runtime 推理、意图分类、Top-K 候选、阈值 / 拒识决策、槽位正则抽取、模型包管理与指标。本程序**只负责部署与运行管理**，不包含数据管理端。

接口契约见 [`../contracts/single-program.openapi.yaml`](../contracts/single-program.openapi.yaml)（tag: `single-program`）；外部管理端参考契约为 [`../contracts/datamanage.openapi.yaml`](../contracts/datamanage.openapi.yaml)（**本程序不实现**）。

> **零业务预设**：二进制不内置任何业务标签、规则或预训练模型。`main.rs` 仅在 `INFERENCE_MODEL_DIR/model.onnx` 存在时加载默认 ONNX 模型；否则不设置默认模型，各 agent 使用通过 `POST .../models` 导入或 `POST .../activate` 激活的模型。空启动后 `/healthz` 返回 `ok`，但 `predict` 返回 `503 MODEL_NOT_READY`，直到导入或训练出模型。重启时会自动恢复磁盘上各 agent 的 active 模型。

## 模块结构

```
inference/
├── Cargo.toml
├── build.rs                    # pyo3 链接配置 / 内嵌运行时构建
├── src/
│   ├── main.rs                 # 启动、加载默认模型、恢复 active、启动训练器、优雅退出
│   ├── bin/
│   │   └── bundled.rs          # 单文件启动器（--features bundled-runtime，缓存自释放）
│   ├── config.rs               # 环境变量配置 + 校验
│   ├── decision.rs             # 阈值 + margin → accept / clarify / fallback
│   ├── model.rs                # Predictor trait、RulePredictor、load_labels、load_tool_map、softmax
│   ├── model_package.rs        # .tar.gz 模型包打包 / 安全解压 / URL 拉取 / sha256 校验
│   ├── model_registry.rs       # agent 模型版本登记、active 持久化与恢复
│   ├── onnx_model.rs           # OnnxPredictor（ort load-dynamic）
│   ├── preprocess.rs           # 归一化、占位符与槽位正则抽取（与 training 侧同规则）
│   ├── segment.rs              # 多句分段
│   ├── server.rs               # 路由与 handler（12 个 path）
│   ├── trainer_embedded.rs     # pyo3 内嵌 Python 训练器与训练运行队列
│   └── lib.rs
└── tests/
    └── contract.rs             # 契约/测试向量校验、open_api_matches_routes、模型包与 tool_map 测试
```

## 构建

GNU 工具链（如 `x86_64-pc-windows-gnu` / w64devkit）下，把 `$HOME/tools/w64devkit/bin` 与 Cargo bin 加入 `PATH` 后构建：

```bash
export PATH="$HOME/tools/w64devkit/bin:$HOME/.cargo/bin:$PATH"
python tools/fetch_ort.py          # 下载 libonnxruntime 到 inference/lib/

cd inference
cargo build
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

`ort` 使用 `load-dynamic` feature，必须通过 `INFERENCE_ORT_DYLIB` 或默认查找路径显式指定 `libonnxruntime`（1.32.0）。GNU 工具链没有 ort 预编译二进制，因此走动态加载；构建/测试时需设 `TMP`/`TEMP` 指向可写目录（系统 temp 权限可能受限），`tools/test_runner.py` 会处理 `python3.dll` / `python312.dll` 的复制。链接 pyo3 时可用 `PYO3_PYTHON` 指定 Python 3.12 解释器。

## 运行

```bash
INFERENCE_ADDR=127.0.0.1:8080 ./target/debug/intent-inference
# 或单文件二进制（首次运行自释放内嵌运行时）：
./dx-isd-linux-x86_64
```

### 环境变量

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `INFERENCE_ADDR` | `0.0.0.0:8080` | 监听地址 |
| `INFERENCE_MODEL_DIR` | `exports/latest` | 仅当含 `model.onnx` 时作为默认模型；否则不设默认模型（predict 503） |
| `INFERENCE_MODEL_VERSION` | `intent-dev` | 默认模型版本号（写入响应） |
| `INFERENCE_DATA_ROOT` | `target/agent-data` | agent 本地样本 / 槽位 / 模型记录 / 训练产物目录 |
| `INFERENCE_ORT_DYLIB` | 平台默认 `libonnxruntime.*` | ONNX Runtime 动态库路径 |
| `INFERENCE_TOKENIZER_MAX_LENGTH` | `64` | ONNX tokenizer 截断长度（1–512） |
| `INFERENCE_INTRA_THREADS` | `4` | ONNX session intra-op 线程数（1–32） |
| `INFERENCE_TRAINING_SRC` | 未设置 | `training/src` 路径；设置后启用进程内 Python 训练器（否则训练接口 503 `TRAINER_UNAVAILABLE`） |
| `INFERENCE_PYTHON_SITE` | 未设置 | 含 torch / transformers 的 venv `site-packages` |
| `INFERENCE_PYTHON_HOME` | `PYTHONHOME`，否则 `target/pyhome` | 内嵌 Python 的 CPython home |
| `INFERENCE_HF_HOME` | `target/hf-cache` | HuggingFace 缓存目录（预下载基座模型后可离线） |
| `INFERENCE_ACCEPT_THRESHOLD` | `0.85` | accept 置信度阈值 τ（0–1） |
| `INFERENCE_MARGIN_THRESHOLD` | `0.10` | top1−top2 最小差 δ（< δ → clarify） |
| `INFERENCE_TOP_K` | `3` | 默认返回候选数（1–10） |
| `INFERENCE_MODEL_CACHE_MAX` | `8` | `predict` 按 `model_version` 指定的非激活模型内存缓存上限（LRU 淘汰，1–128） |
| `INFERENCE_MAX_BODY_BYTES` | `8388608`（8 MB） | 普通请求体上限；模型包导入单独上限 2 GB |
| `DX_ISD_RUNTIME_DIR` | 平台缓存目录 | 单文件二进制自释放根目录（Linux `~/.cache/dx-isd/runtime-<hash>`，Windows `%LOCALAPPDATA%\dx-isd\...`） |

### 模型加载链

1. `INFERENCE_MODEL_DIR/model.onnx` 存在 → 加载为默认 ONNX 预测器（ort `load-dynamic`）。
2. 不存在 → 不设置默认模型；predict 依赖各 agent 通过模型导入/训练激活的版本，未激活则返回 `503 MODEL_NOT_READY`。
3. 启动末尾调用 `registry.restore_active()`，从磁盘恢复各 agent 上次生效版本。

Rust 侧不内置任何意图清单；标签和工具映射均来自模型目录或接口配置。训练数据与示例标签仅位于 `training/data/`，用于演示训练与契约测试。

## 支持的基座模型架构

不局限于 `bert-base-chinese`：训练侧使用 `AutoTokenizer` + `AutoModelForSequenceClassification`，支持 HuggingFace transformers 的编码器分类模型（BERT、RoBERTa、MacBERT、ERNIE、ALBERT、DeBERTa、DistilBERT 等）。导出 ONNX 时按模型 `forward` 签名自动决定是否包含 `token_type_ids`，Rust 推理端按 ONNX 模型实际声明的输入张量列表动态构造输入，并读取模型目录 `preprocess.json` 控制是否小写/占位符替换。`predict` 的 `model_version` 参数指**已训练导出的模型版本号**（不是 `bert-base-chinese` 这种未微调底座名；指定底座训练请用 `training-runs` 的 `base_model`）。

## 接口

权威定义见 [`../contracts/single-program.openapi.yaml`](../contracts/single-program.openapi.yaml)。

### `GET /healthz`

```json
{"status": "ok", "model_version": "intent-dev"}
```

### `GET /metrics`

Prometheus 文本格式（`inference_requests_total`、`inference_errors_total`、`inference_latency_ms_total`）。

### `POST /v1/agents/{id}/predict`

请求：`{"text": "...", "top_k": 3, "multi_intent": false, "multi_segment": false, "model_version": "可选-指定模型版本"}`

- `model_version`（可选）：全局按模型版本号查找本地已登记的模型（已导入或已训练完成），未加载时自动加载并预热后放入内存 LRU 缓存（默认最多 8 个非激活模型，`INFERENCE_MODEL_CACHE_MAX` 可调，各 agent 当前激活的 active 模型常驻不淘汰）。缺省或传空以外的未传字段时走 `agent_id` 的当前 active 模型（无则回退默认模型）。
- 指定 `model_version` 只影响本次请求，**不改变**任何 agent 的 active 槽位；查找范围是全局模型池（跨 agent 已登记版本均可命中）。版本不存在返回 `404 MODEL_VERSION_NOT_FOUND`，模型文件缺失/加载失败返回 `503 MODEL_LOAD_FAILED`，空白字符串返回 `400 INVALID_ARGUMENT`。

响应字段：`intent`、`confidence`、`candidates[{intent,score}]`、`intents?[{intent,confidence,tool}]`、`segments?[{text,start,end,intent,confidence,slots,decision}]`、`slots[{slot,text,start,end}]`、`decision`（`accept` / `clarify` / `fallback`）、`tool`（string | null）、`model_version`、`request_id`。

- 空文本或纯空白 → `400 INVALID_ARGUMENT`；未导入/训练任何模型 → `503 MODEL_NOT_READY`。错误体统一为 `{"code","message","request_id"}`。
- `confidence` 即 Top-1 候选的 score；`decision` 由阈值 τ 与 margin δ 决定。
- `multi_intent: true` 时返回 `intents[]`（多个高分候选）；`multi_segment: true` 时按 `。！？；!?;\n` 分句逐句识别并返回 `segments[]`（顶层 decision 汇总：任一段 fallback → fallback，全 accept → accept）。
- 槽位来自 `PUT /v1/agents/{id}/slots` 或模型包 `slots.json` 配置的正则规则；未配置时 `slots` 为空数组。模型只有意图分类头，没有 BIO 槽位模型。

### 自管理接口（无需管理端）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/v1/config` | 热更新 `accept_threshold` / `margin_threshold` |
| `PUT` | `/v1/agents/{id}/labels` | 保存该 agent 本地标签表（后续训练请求未带 `labels` 时自动使用） |
| `GET` / `PUT` | `/v1/agents/{id}/slots` | 查询 / 配置槽位正则规则（`pattern` 可为内置名 `phone`/`url`/`order_id`/`amount` 或正则） |
| `POST` | `/v1/agents/{id}/samples` | 追加写本地 `samples.jsonl`（JSON `{"samples":[{"text","label"}]}`） |
| `POST` | `/v1/agents/{id}/training-runs` | 触发进程内训练，异步入队返回 `202 TrainingRun`；成功后自动导出 ONNX 并热加载为 active；训练器未启用时 503 `TRAINER_UNAVAILABLE` |
| `GET` | `/v1/agents/{id}/training-runs` | 列出该 agent 的训练记录（`{"items":[...]}`） |
| `GET` | `/v1/training-runs/{run_id}` | 查询训练状态（`queued`/`running`/`succeeded`/`failed`）、指标、错误 |
| `GET` | `/v1/agents/{id}/models` | 模型版本列表与 `active_model_version` |
| `POST` | `/v1/agents/{id}/models` | 三种导入：`{"model_dir","version"}` / `{"url","sha256?","version?"}` / `application/gzip` 上传 `.tar.gz` 原始 body（query `version?`/`activate?`/`sha256?`）；`activate` 默认 true，false 返回 201 仅登记 |
| `POST` | `/v1/agents/{id}/models/{version}/activate` | 热切换 / 回滚生效模型版本 |
| `GET` | `/v1/agents/{id}/models/{version}/package` | 下载该版本 `.tar.gz` 模型包，供外部管理端或其它节点分发 |

### 模型包格式与 `tool_map`

`.tar.gz` 根目录必需：`model.onnx`、`tokenizer.json`、`labels.json`（导出产生 `model.onnx.data` 时必带）；可选：`manifest.json`（含 `version` 等）、`tool_map.json`、`preprocess.json`、`slots.json`。

`tool` 映射优先级（高 → 低）：`tool_map.json` > `labels.json` 中的 `tool` 字段 > `manifest.json.tool_map` > 缺省回退（非 `fallback.` 开头的 intent 把 `.` 替换为 `_`，`fallback.*` 返回 `null`）。模型包自带 `slots.json` 在激活时加载为该 agent 的槽位规则。

## 测试

```bash
make lint
make test
make contract-check   # python deploy/verify_contract.py contracts
```

`inference/tests/contract.rs::open_api_matches_routes` 会自动比对 `server.rs` 路由与 `contracts/single-program.openapi.yaml`；改动路由必须同步契约。单文件与 Docker 端到端验证脚本为 `tools/test_single_binary.py` 与 `tools/test_docker.py`。
