# training — 意图识别训练与模型导出（Python）

Python 侧负责数据校验与数据准备、BERT 类意图分类模型训练、评估与 ONNX 导出。训练代码由两种方式复用：

- 命令行脚本（`scripts/`）用于本地离线训练与导出；
- 内嵌包（`src/intent_training/`）由 Rust 主进程通过 pyo3 在进程内调用，对应 `POST /v1/agents/{id}/training-runs`，训练成功后自动导出 ONNX 并热加载为 active 模型。

> **能力边界**：当前为**意图分类**模型（单标签，BERT 类，ONNX opset 18），没有联合 BIO 槽位深度模型。运行时槽位抽取由 `inference` 侧的正则规则配置完成，模型包可携带 `slots.json`。`training/data/` 下的 6 个意图与 180 条示例样本**仅用于演示训练与契约测试**，不会作为单文件二进制或 Docker 镜像的业务预设。

## 目录

```
training/
├── pyproject.toml            # 包与工具配置（ruff / pytest）
├── requirements.txt          # 运行依赖（与 pyproject [project].dependencies 一致）
├── requirements-dev.txt      # 开发依赖（-r requirements.txt + pytest / ruff）
├── configs/baseline.yaml     # 默认训练配置（模型、超参、数据路径）
├── data/
│   ├── labels.json           # 意图标签表（顺序 = 模型类别下标；可带可选 "tool" 字段）
│   ├── rules.json            # 示例关键词规则（仅契约测试 / RulePredictor 使用，非运行时默认）
│   ├── sample/samples.jsonl  # 示例样本（含槽位标注示例，占位用）
│   ├── processed/            # make_sample_data.py 产出（不入 Git）
│   └── versions/             # build_dataset.py 产出的带版本数据集（不入 Git）
├── scripts/
│   ├── make_sample_data.py   # 示例数据 → 分层切分 train/dev/test
│   ├── validate_data.py      # 数据校验（schema / 空文本 / 标签 / 重复）
│   ├── build_dataset.py      # 飞轮：候选池 + 历史数据 → 带版本训练集
│   ├── train.py              # 训练入口（--config / --set）
│   ├── evaluate.py           # 测试集评估（写 metrics）
│   └── export_model.py       # 导出推理服务可加载的目录
├── src/intent_training/      # 可复用包（runner / embedded / export / labels ...）
└── tests/
```

## 快速开始

需要 **Python 3.12**（`python3.12` 或 `py -3.12`）与 `uv`（可用 `python3.12 -m uv` 调用）。

```bash
cd training

# 1. 虚拟环境 + 依赖
python3.12 -m uv venv --python 3.12 .venv
python3.12 -m uv pip install --python .venv/bin/python -e . --group dev
# Windows: .venv/Scripts/python.exe

# 2. 示例数据 → 分层切分（演示用，真实标注数据到位后替换）
.venv/bin/python scripts/make_sample_data.py

# 3. 校验
.venv/bin/python scripts/validate_data.py --data data/processed/train.jsonl

# 4. 训练（首次会下载预训练模型；当前基座 bert-base-chinese）
#    HF_HOME 可指向可写目录，国内网络可设 HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="${PWD}/.cache/hf"
.venv/bin/python scripts/train.py --config configs/baseline.yaml

# 5. 评估（冻结测试集）
.venv/bin/python scripts/evaluate.py \
  --model experiments/<run_id>/model --test data/processed/test.jsonl

# 6. 导出（--onnx 生成 model.onnx + 可选 model.onnx.data；需 onnx / onnxscript）
.venv/bin/python scripts/export_model.py \
  --model experiments/<run_id>/model --version intent-2027.01.01 --onnx \
  --metrics experiments/<run_id>/metrics.json

# 测试与 lint
.venv/bin/python -m pytest tests -q
.venv/bin/python -m ruff check src scripts tests
.venv/bin/python -m ruff format --check src scripts tests
```

## 内嵌训练与 `tool_map`

进程内训练入口为 `intent_training/runner.py::run_training`（`scripts/train.py` 与 `intent_training/embedded.py` 共用）：

```python
run_training(
    cfg, labels,
    samples=None,          # 可选内存样本 [{"text","label"}]，为 None 时读取 cfg.data 指定文件
    export_dir="exports",
    version="intent-latest",
    export_onnx=True,
    tool_map=None,         # 可选 intent → tool 映射，导出时写入 tool_map.json
)
```

`write_export_bundle`（`intent_training/export.py`）同样接受 `tool_map` 参数，会把 `labels.json` 中的可选 `"tool"` 字段与传入的 `tool_map` 合并（后者优先），仅保留标签表内存在的 intent，并输出 `tool_map.json` 及写入 `manifest.json.tool_map`。`LabelTable.from_file` 支持 `{"version":"1","intents":[{"id":"...","tool":"..."}]}` 与纯字符串数组两种形式，`"tool"` 字段可选。

HTTP 触发训练时可带 `tool_map`：`POST /v1/agents/{id}/training-runs`，请求体支持 `notes`、`samples`、`labels`、`epochs`、`batch_size`、`base_model`、`tool_map`；运行 `POST /v1/agents/{id}/labels` 保存的本地标签表会在训练请求未带 `labels` 时自动使用。训练接口契约见 [`../contracts/single-program.openapi.yaml`](../contracts/single-program.openapi.yaml)（本程序实现），外部管理端参考契约见 [`../contracts/datamanage.openapi.yaml`](../contracts/datamanage.openapi.yaml)（本程序不实现）。

推理侧 `tool` 映射优先级：`tool_map.json` > `labels.json` 的 `tool` 字段 > `manifest.json.tool_map` > 缺省回退（非 `fallback.` 开头把 `.` 替换为 `_`，`fallback.*` 返回 `null`）。

## 数据飞轮用法（候选池 → 训练集）

```bash
.venv/bin/python scripts/build_dataset.py \
  --pool data/pool/verified.jsonl --seed data/sample/samples.jsonl --version v2027.01.01
# 产出 data/versions/v2027.01.01/{train,dev,test}.jsonl + manifest.json
```

规则：去重 → 新样本优先进训练集（`--seed-ratio`）→ 历史数据按标签分层切分。样本池治理、标注任务、数据集版本与发布审批属于外部管理端系统，不在本二进制中实现。

## 产物结构

`train.py` 输出 `experiments/<run_id>/`：

```
config.yaml            # 配置快照
run_meta.json          # 时间、配置、标签表
metrics.json           # 验证集指标（macro_f1 / accuracy / top3_accuracy / ece ...）
model/                 # HF 权重 + tokenizer + labels.json + preprocess.json
checkpoints/           # 训练中间产物
```

`export_model.py` / `write_export_bundle` 输出 `exports/<version>/`，根目录即推理服务与 `.tar.gz` 模型包所需的布局：

```
model.onnx             # ONNX 意图分类模型（--onnx 时）
model.onnx.data        # 可选外部数据文件（导出产生时必带）
tokenizer.json / tokenizer_config.json / config.json
labels.json            # {"version":"1","intents":[{"id":"...","tool":"..."}]}
preprocess.json
tool_map.json          # 有 tool 映射时
manifest.json          # version、num_classes、intents、metrics、可选 tool_map
```

## 约定

- **预处理规则只有一份定义**：`src/intent_training/preprocessing.py`，导出 `preprocess.json`；在线侧 `inference/src/preprocess.rs` 使用同一顺序与占位符（phone → url → order_id → amount）。
- 标签顺序以 `labels.json` 为准（`intents` 数组下标 = 模型输出类别下标）。
- 测试集冻结，只在评估时使用；调参只看验证集。
- 训练固定 `train.seed`，同 seed 两次结果一致。
- 依赖分组：训练依赖在 `[project].dependencies`，开发依赖在 `[dependency-groups].dev`。

## 示例训练记录（2027-01-01，仅供演示）

- 基座：`bert-base-chinese`（`configs/baseline.yaml`）
- 数据：`training/data/labels.json` 6 个意图（`weather.query` / `time.query` / `chat.exit` / `fallback.chitchat` / `fallback.complex` / `fallback.unknown`），`samples.jsonl` 180 条 → 分层切分 train/dev/test = 144 / 18 / 18
- 训练：5 epochs，CPU，`train_loss 1.351`；dev `accuracy 0.778 / macro_f1 0.703`
- 测试集：`accuracy 0.833 / macro_f1 0.754 / top3 0.889`（18 条，样本少，波动大）
- 导出：`exports/intent-2027.01.01/` — `model.onnx`（opset 18，ir 10，输入 `input_ids` / `attention_mask` / `token_type_ids`，输出 `logits`）+ `model.onnx.data`（409MB）+ tokenizer + labels.json
- 验证：onnxruntime 加载推理通过

> 说明：数据量很小（每类 20–35 条），指标只说明流程跑通，不代表真实效果；该模型与标签不随 Release 二进制或 Docker 镜像发布。
