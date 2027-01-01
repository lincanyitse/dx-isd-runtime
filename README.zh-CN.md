# dx-isd — Intent Slot Detector 运行时

[![CI](https://github.com/lincanyitse/dx-isd-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/lincanyitse/dx-isd-runtime/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-stable-000000?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32.0-005A9C?logo=onnx&logoColor=white)](https://onnxruntime.ai/)

[English](README.md) · [设计文档](docs/) · [贡献指南](CONTRIBUTING.md) · [安全说明](SECURITY.md)

**dx-isd** 是一个面向 **Agent 的意图接入运行时**，以单一进程交付：Rust HTTP + ONNX Runtime 在线推理，叠加可选的 pyo3 内嵌 Python 3.12 训练与模型热切换。Agent 调用 `POST /v1/agents/{id}/predict` 获取意图、置信度、工具名、槽位值与 `accept` / `clarify` / `fallback` 决策，据此决定调用哪个工具。

> **零业务预设**：单文件二进制与两个 Docker 镜像均**不内置任何业务标签（没有 `weather.*` / `time.*` 等预置意图）、规则或预训练业务模型**。空启动时 `/healthz` 返回 `200 {"status":"ok", ...}`，但 `predict` 返回 `503 MODEL_NOT_READY`，直到通过接口导入模型包，或配置 labels/samples 后触发进程内训练。`training/data/` 下的 6 个意图标签与 180 条示例样本**仅作训练演示**，不会被运行时默认加载。

## 范围与边界

| 本仓库负责 | 外部管理端系统负责（本仓库不提供） |
| --- | --- |
| 部署与运行：在线推理、模型导入/拉取/上传/下载、热切换与回滚、阈值热更新、可选进程内训练 | 样本池治理、人工标注任务、数据集版本、发布审批、管理界面 |
| 本地 per-agent 的 `labels.json`、`samples.jsonl`、`slots.json`、模型记录与指标 | 业务数据库、审批流、审计流程 |

两份 OpenAPI 契约严格分离，避免把本程序实现的能力与外部管理端能力混在一起：

| 契约 | 定位 |
| --- | --- |
| [`contracts/single-program.openapi.yaml`](contracts/single-program.openapi.yaml) | **本二进制实现**（tag `single-program`）：12 个 path，覆盖健康检查、指标、预测、阈值、标签、槽位、样本、训练运行、模型导入/激活/下载。 |
| [`contracts/datamanage.openapi.yaml`](contracts/datamanage.openapi.yaml) | **外部管理端参考契约**，需部署在独立 base_url；**本二进制不实现**。 |

## 特性

- **单文件二进制**：Linux x86_64、Linux ARM64、macOS Apple Silicon、Windows x86_64，内嵌 `libonnxruntime`、CPython 3.12 运行库与标准库、训练 Python 源码。
- **Rust 推理热路径**（ONNX Runtime `load-dynamic`）：tokenizer、意图分类、Top-K 候选、阈值/margin 决策（`accept` / `clarify` / `fallback`）、Prometheus 指标、请求 ID。
- **可选 pyo3 内嵌 Python 训练**：异步训练运行（`queued` → `running` → `succeeded` / `failed`）、自动导出 ONNX 并原子热加载新模型，无需重启；检测到带 `torch`/`transformers` 的 Python 3.12 环境时自动启用，否则训练接口返回 `503 TRAINER_UNAVAILABLE`，推理与模型管理保持可用。
- **模型包生命周期**：本机目录导入、URL 拉取（可选 `sha256`）、上传原始 `.tar.gz`；激活/回滚任意版本；下载模型包 `.tar.gz` 分发到其它节点；重启自动恢复各 agent 的 active 模型。
- **按 agent 配置槽位正则**：`GET`/`PUT /v1/agents/{id}/slots`（内置 `phone` / `url` / `order_id` / `amount` 或 Rust 正则），模型包内 `slots.json` 在激活时自动加载。
- **多意图与多句分段**：`multi_intent` 筛选高分候选；`multi_segment` 按句切分并逐句预测。

**能力边界（如实说明）**：模型是**意图分类器**（BERT 类，ONNX opset 18），没有联合 BIO 槽位深度模型；槽位来自配置的正则规则（未配置则 `slots` 为空数组）；`multi_intent` 是对分类分数的候选筛选，不是独立多标签头；`tool` 来自模型包 `tool_map`（见下文），不是运行时注册接口。

## 架构

```mermaid
flowchart LR
  AGENT["Agent 应用<br/>predict / config / slots"]
  BIN["dx-isd 单文件二进制或 Docker 容器<br/>Rust HTTP + ONNX Runtime"]
  EXT["外部管理端<br/>标注、数据集、发布审批"]
  PY["内嵌 Python 3.12 worker (pyo3)<br/>可选训练 + ONNX 导出"]
  PKG[("模型包 .tar.gz<br/>model.onnx + tokenizer + labels + tool_map")]

  AGENT -->|"POST /v1/agents/{id}/predict"| BIN
  BIN -->|"intent, confidence, slots, tool, decision"| AGENT
  EXT -->|"推送：上传 .tar.gz / URL 拉取 / 本机目录"| BIN
  BIN -->|"拉取：GET .../models/{version}/package"| EXT
  BIN <-->|"进程内训练（可选）"| PY
  PY -->|"导出 + 热激活"| PKG
  PKG --> BIN
```

## 快速开始 A：单文件二进制

1. 从 [GitHub Releases](https://github.com/lincanyitse/dx-isd-runtime/releases) 下载对应平台二进制（`dx-isd-linux-x86_64`、`dx-isd-linux-aarch64`、`dx-isd-macos-arm64`、`dx-isd-windows-x86_64.exe`）与 `.sha256` / `SHA256SUMS`。

```bash
sha256sum -c dx-isd-linux-x86_64.sha256
chmod +x dx-isd-linux-x86_64
./dx-isd-linux-x86_64
```

首次运行会把内嵌运行时自释放到缓存目录（Linux `~/.cache/dx-isd/runtime-<hash>`、macOS `~/Library/Caches/dx-isd/...`、Windows `%LOCALAPPDATA%\dx-isd\...`，可用 `DX_ISD_RUNTIME_DIR` 覆盖），随后监听 `0.0.0.0:8080`（`INFERENCE_ADDR` 覆盖）。

2. 检查健康状态与空启动预测：

```bash
curl -s http://127.0.0.1:8080/healthz
# {"status":"ok","model_version":"..."}

curl -s -i -X POST http://127.0.0.1:8080/v1/agents/demo/predict \
  -H 'Content-Type: application/json' -d '{"text":"你好"}'
# HTTP/1.1 503 Service Unavailable
# {"code":"MODEL_NOT_READY","message":"...","request_id":"req-1"}
```

`503 MODEL_NOT_READY` 是预期行为：此时尚未训练或导入任何模型。空文本或纯空白文本返回 `400 INVALID_ARGUMENT`。下面两种方式任选其一即可让 `predict` 生效。

### 方式 1 — 配置标签并训练（需 Python 3.12 + torch）

```python
import json, time, urllib.request

BASE = "http://127.0.0.1:8080"

def call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return r.status, json.loads(r.read())

labels = ["order.status", "order.cancel", "fallback.unknown"]
call("PUT", "/v1/agents/demo/labels", {"labels": labels})
call("PUT", "/v1/agents/demo/slots", {
    "slots": [{"name": "order_id", "pattern": "order_id"}]
})
samples = [
    {"text": "查一下我的订单状态", "label": "order.status"},
    {"text": "订单到哪了", "label": "order.status"},
    {"text": "取消我的订单", "label": "order.cancel"},
    {"text": "我不想买了，退单", "label": "order.cancel"},
    {"text": "今天天气怎么样", "label": "fallback.unknown"},
    {"text": "讲个笑话", "label": "fallback.unknown"},
]
call("POST", "/v1/agents/demo/samples", {"samples": samples})
status, run = call("POST", "/v1/agents/demo/training-runs", {
    "labels": labels, "samples": samples, "epochs": 2,
    "tool_map": {"order.status": "get_order_status", "order.cancel": "cancel_order"},
})
print("run:", run["run_id"])
while True:
    _, run = call("GET", "/v1/training-runs/" + run["run_id"])
    if run["status"] in ("succeeded", "failed"):
        break
    time.sleep(2)
print("training:", run["status"], run.get("error"))
if run["status"] == "succeeded":
    print("predict:", call("POST", "/v1/agents/demo/predict", {"text": "取消我的订单"})[1])
```

训练 `succeeded` 后会自动导出 ONNX 并热加载为该 agent 的生效模型；`tool` 由 `tool_map` 解析（此处为 `cancel_order`），`slots` 使用配置的正则规则。若训练器未启用，训练接口返回 `503 TRAINER_UNAVAILABLE`，请改用方式 2。

### 方式 2 — 导入已训练的模型包

```bash
curl -X POST http://127.0.0.1:8080/v1/agents/demo/models \
  -H 'Content-Type: application/gzip' \
  --data-binary @model-v1.tar.gz

curl -X POST http://127.0.0.1:8080/v1/agents/demo/predict \
  -H 'Content-Type: application/json' -d '{"text":"取消我的订单"}'
```

包结构与三种导入方式见[模型包与分发](#模型包与分发)。

## 快速开始 B：Docker

镜像发布于 GHCR，支持 `linux/amd64` + `linux/arm64`；`:latest` 与 `:latest-inference` 对应最新版本。

```bash
# 完整镜像：Rust 推理 + Python 3.12 + CPU torch + 训练代码
docker pull ghcr.io/lincanyitse/dx-isd-runtime:latest
docker run -d --name dx-isd -p 8091:8091 -v dxisd-data:/data \
  ghcr.io/lincanyitse/dx-isd-runtime:latest

curl -s http://127.0.0.1:8091/healthz
```

两种镜像均暴露 `8091`、挂载 `/data` 数据卷，且**不内置业务标签/规则/模型**（初始 `predict` 返回 `503 MODEL_NOT_READY`）。只需导入外部训练好的模型包时，使用轻量推理镜像：

```bash
docker pull ghcr.io/lincanyitse/dx-isd-runtime:latest-inference
docker run -d --name dx-isd-infer -p 8091:8091 -v dxisd-data:/data \
  ghcr.io/lincanyitse/dx-isd-runtime:latest-inference
```

`-inference` 镜像不含 torch，训练接口返回 `503 TRAINER_UNAVAILABLE`，模型导入、下载、激活与推理均正常。

## 模型包与分发

`.tar.gz` 包（或本机模型目录）根目录包含：

| 文件 | 必需 | 说明 |
| --- | --- | --- |
| `model.onnx` | 是 | ONNX 意图分类器（opset 18，输入 `input_ids` / `attention_mask` / `token_type_ids`，输出 `logits`） |
| `tokenizer.json` | 是 | HuggingFace tokenizer |
| `labels.json` | 是 | `{"version":"1","intents":[{"id":"...","tool":"..."}]}`（或纯字符串数组），顺序即类别下标 |
| `model.onnx.data` | 导出时必带 | ONNX 外部数据文件，须与 `model.onnx` 一同存在 |
| `manifest.json` | 否 | 含 `version`、`intents`、`metrics`，可选 `tool_map` |
| `tool_map.json` | 否 | `intent → tool` 映射 |
| `preprocess.json` | 否 | 预处理配置 |
| `slots.json` | 否 | 槽位正则规则，激活时加载为该 agent 的规则 |

**`tool` 映射优先级**（从高到低）：`tool_map.json` > `labels.json` 中的 `tool` 字段 > `manifest.json.tool_map` > 缺省回退（非 `fallback.` 开头的 intent 将 `.` 替换为 `_`，如 `weather.query` → `weather_query`；`fallback.*` → `null`）。

`POST /v1/agents/{id}/models` 支持三种导入（`activate` 默认 `true`；`activate=false` 仅登记并返回 `201`）：

```bash
# 1. 本机目录（必须带 version）
curl -X POST http://127.0.0.1:8080/v1/agents/demo/models \
  -H 'Content-Type: application/json' \
  -d '{"model_dir":"/srv/models/intent-v1","version":"intent-v1"}'

# 2. URL 拉取（可选 sha256、version、activate）
curl -X POST http://127.0.0.1:8080/v1/agents/demo/models \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://models.example.org/intent-v1.tar.gz","sha256":"<hex>","version":"intent-v1"}'

# 3. 直接上传 .tar.gz（query 参数 version? / activate? / sha256?）
curl -X POST 'http://127.0.0.1:8080/v1/agents/demo/models?activate=true' \
  -H 'Content-Type: application/gzip' --data-binary @intent-v1.tar.gz
```

下载已登记版本，供外部管理端或集群内其它节点分发：

```bash
curl -o intent-v1.tar.gz \
  http://127.0.0.1:8080/v1/agents/demo/models/intent-v1/package

# 在另一节点导入：
curl -X POST http://<other-node>:8080/v1/agents/demo/models \
  -H 'Content-Type: application/gzip' --data-binary @intent-v1.tar.gz

# 手动切换/回滚生效版本：
curl -X POST http://127.0.0.1:8080/v1/agents/demo/models/intent-v1/activate
```

`GET /v1/agents/{id}/models` 返回 `{"items":[ModelRecord],"active_model_version":"..."}`；重启后自动恢复 active 模型。

## 启用进程内训练

单文件二进制已内嵌 CPython 3.12 运行库与标准库，但**不含 PyTorch 与训练依赖**（体积太大）。当检测到带 `torch`/`transformers` 的 Python 3.12 `site-packages` 时自动开启训练，两种方式：

```bash
# 一键搭建（下载的 uv → 建 Python 3.12 train-venv → 安装 CPU torch 与 requirements；不现场编译 CPython）
python tools/setup_trainer_env.py [--dir <运行时释放目录>] [--mirror <pypi镜像>] [--torch-index <torch源>]

# 若 --dir 指向单文件释放的运行时根目录，重启单文件即可零环境变量自动开启训练。
# 否则显式指定 site-packages：
INFERENCE_PYTHON_SITE=/path/to/train-venv/lib/python3.12/site-packages ./dx-isd-linux-x86_64
```

国内网络加速可选参数：`PIP_INDEX=https://mirrors.ustc.edu.cn/pypi/simple`、`HF_ENDPOINT=https://hf-mirror.com`，以及 `--mirror https://mirrors.ustc.edu.cn/pypi/simple --torch-index https://mirrors.ustc.edu.cn/pypi/simple`；若 `libonnxruntime` 下载受限，可用 `ORT_SO=/path/to/libonnxruntime.so` 指向本地动态库。

源码构建可额外设置 `INFERENCE_TRAINING_SRC`（`training/src` 路径）与 `INFERENCE_PYTHON_HOME`（缺省沿用 `PYTHONHOME`）。训练器不可用时 `POST /v1/agents/{id}/training-runs` 返回 `503 TRAINER_UNAVAILABLE`。

## HTTP 接口总览

以下接口全部由本二进制实现，权威定义见 [`contracts/single-program.openapi.yaml`](contracts/single-program.openapi.yaml)。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | `{"status":"ok","model_version":"..."}` |
| `GET` | `/metrics` | Prometheus 文本指标 |
| `POST` | `/v1/agents/{id}/predict` | 意图 + 置信度 + 候选 + 槽位 + 决策 + 工具；可选 `model_version` 指定已登记模型版本（找不到返回 404 `MODEL_VERSION_NOT_FOUND`） |
| `POST` | `/v1/config` | 热更新 `accept_threshold` / `margin_threshold` |
| `PUT` | `/v1/agents/{id}/labels` | 保存本地标签表（后续训练请求未带 `labels` 时自动使用） |
| `GET` | `/v1/agents/{id}/slots` | 查询槽位正则规则 |
| `PUT` | `/v1/agents/{id}/slots` | 配置槽位正则规则 |
| `POST` | `/v1/agents/{id}/samples` | 追加 `{"samples":[{"text","label"}]}` 到本地 `samples.jsonl`（JSON，非 NDJSON） |
| `POST` | `/v1/agents/{id}/training-runs` | 入队进程内训练 → `202 TrainingRun`（`queued\|running\|succeeded\|failed`） |
| `GET` | `/v1/agents/{id}/training-runs` | 列出训练记录（`{"items":[...]}`） |
| `GET` | `/v1/training-runs/{run_id}` | 查询训练状态、指标、错误 |
| `GET` | `/v1/agents/{id}/models` | 列出已登记版本 + `active_model_version` |
| `POST` | `/v1/agents/{id}/models` | `model_dir` / `url` / `application/gzip` 三种导入方式 |
| `POST` | `/v1/agents/{id}/models/{version}/activate` | 热切换 / 回滚生效版本 |
| `GET` | `/v1/agents/{id}/models/{version}/package` | 下载 `.tar.gz` 模型包 |

错误体统一为 `{"code","message","request_id"}`，每个响应也带 `x-request-id` 头。外部管理端接口（样本池、标注、数据集版本、发布审批）见 [`contracts/datamanage.openapi.yaml`](contracts/datamanage.openapi.yaml)，**本二进制不实现**。

### 关键环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `INFERENCE_ADDR` | `0.0.0.0:8080` | 监听地址 |
| `INFERENCE_MODEL_DIR` | `exports/latest` | **仅当该目录存在 `model.onnx` 时**作为默认模型加载 |
| `INFERENCE_DATA_ROOT` | `target/agent-data` | 各 agent 样本、槽位、模型记录、训练运行目录 |
| `INFERENCE_ORT_DYLIB` | 平台默认 | 显式指定 `libonnxruntime` 动态库 |
| `INFERENCE_TRAINING_SRC` | 未设置 | 设置后启用内嵌 Python 训练器 |
| `INFERENCE_PYTHON_SITE` | 未设置 | 含 `torch` / `transformers` 的 site-packages |
| `INFERENCE_PYTHON_HOME` | `PYTHONHOME` | 内嵌 Python 的 CPython home |
| `INFERENCE_HF_HOME` | `target/hf-cache` | HuggingFace 缓存 / 预训练模型下载目录 |
| `INFERENCE_ACCEPT_THRESHOLD` | `0.85` | `accept` 最低置信度 |
| `INFERENCE_MARGIN_THRESHOLD` | `0.10` | top1−top2 最小分差，小于则 `clarify` |
| `INFERENCE_TOP_K` | `3` | 默认候选数（1–10） |
| `INFERENCE_MODEL_CACHE_MAX` | `8` | `predict` 指定 `model_version` 时的非激活模型 LRU 内存缓存上限 |
| `INFERENCE_MAX_BODY_BYTES` | `8388608`（8 MB） | JSON 请求体上限（模型包导入另有 2 GB 独立上限） |

## 服务器 systemd 部署

同时提供源码部署方式：`make package` 打出包含二进制、`libonnxruntime.so`、训练代码与部署脚本的 tar.gz；`make deploy` 通过 SSH 上传并在远端执行幂等的 `deploy/deploy.sh`，完成后检查 `/healthz`。systemd 服务默认监听 `8091`，安装根目录 `/opt/dx-isd`。

```bash
make package MODEL_VERSION=v0.1.0
make deploy HOST=203.0.113.10 USER=root DEST=/opt/dx-isd SERVICE_PORT=8091

# 目标机运维：
systemctl status dx-isd
journalctl -u dx-isd -f
```

`203.0.113.10` 是 RFC 5737 文档保留地址，请替换为真实主机。`PIP_INDEX`、`TORCH_INDEX`、`HF_ENDPOINT`、`ORT_SO` 均可按网络环境覆盖。

> **安全提醒**：HTTP 接口**默认无鉴权、无 TLS**。请仅监听内网或在前面加带鉴权的反向代理，切勿把无鉴权端口直接暴露公网。详见 [SECURITY.md](SECURITY.md)。

## 开发

环境搭建、质量门禁（`make check` / `make lint` / `make test` / `make contract-check`）、契约同步规则与发布前隐私检查见 [CONTRIBUTING.md](CONTRIBUTING.md)；背景与设计文档见 [`docs/`](docs/)。

## 许可证

MIT — 见 [LICENSE](LICENSE)。
