# dx-isd — Intent Slot Detector Runtime

[![CI](https://github.com/lincanyitse/dx-isd-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/lincanyitse/dx-isd-runtime/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-stable-000000?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32.0-005A9C?logo=onnx&logoColor=white)](https://onnxruntime.ai/)

[中文文档](README.zh-CN.md) · [设计文档](docs/) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

**dx-isd** is an **agent-facing intent routing runtime** packaged as a single process: Rust HTTP + ONNX Runtime inference, with an optional pyo3-embedded Python 3.12 trainer and hot model switching. Agents call `POST /v1/agents/{id}/predict` to get an intent, confidence, tool name, slot values, and an accept/clarify/fallback decision, then decide which tool to invoke.

> **Zero business presets**: the single-file binary and both Docker images ship with **no pre-trained business model, no built-in intent labels (no `weather.*`, `time.*`, etc.), and no preset slot rules**. A fresh start serves `/healthz` with `200 {"status":"ok", ...}`, but `predict` returns `503 MODEL_NOT_READY` until you import a model package or configure labels/samples and run in-process training. The 6 labels and 180 sample utterances under `training/data/` are **training examples only**, never loaded as runtime defaults.

## Scope

| In this repository | Outside this repository (external management system) |
| --- | --- |
| Deployment & runtime: online inference, model import/pull/upload/download, hot activation & rollback, threshold hot updates, optional in-process training | Sample pool governance, human labeling tasks, dataset versioning, release approval, management UI |
| Local per-agent `labels.json`, `samples.jsonl`, `slots.json`, model registry and metrics | Any persistent business database or audit workflow |

The two OpenAPI contracts are deliberately separated so implementations cannot be confused:

| Contract | Role |
| --- | --- |
| [`contracts/single-program.openapi.yaml`](contracts/single-program.openapi.yaml) | **Implemented by this binary** (tag `single-program`): 12 paths covering health, metrics, predict, config, labels, slots, samples, training runs, and model import/activation/download. |
| [`contracts/datamanage.openapi.yaml`](contracts/datamanage.openapi.yaml) | **Reference contract for an external management system** deployed at a separate base URL. **Not implemented by dx-isd.** |

## Features

- **Single-file binary** for Linux x86_64, Linux ARM64, macOS Apple Silicon, and Windows x86_64, embedding `libonnxruntime`, CPython 3.12 runtime + standard library, and the training Python sources.
- **Rust inference hot path** via ONNX Runtime (`load-dynamic`): tokenization, intent classification, Top-K candidates, threshold/margin decisions (`accept` / `clarify` / `fallback`), Prometheus metrics, and request IDs.
- **Optional embedded Python training** via pyo3: asynchronous training runs (`queued` → `running` → `succeeded` / `failed`), automatic ONNX export, and atomic hot activation of the resulting model version without restarting. Available when a Python 3.12 environment with `torch`/`transformers` is detected; otherwise training endpoints return `503 TRAINER_UNAVAILABLE` while inference and model management keep working.
- **Model package lifecycle**: import from a local directory, pull from a URL (optional `sha256`), or upload a raw `.tar.gz`; activate/roll back to any registered version; download a version as `.tar.gz` for distribution to other nodes. Active models are restored from disk on restart.
- **Configurable slot extraction** per agent via `GET`/`PUT /v1/agents/{id}/slots` (built-in `phone` / `url` / `order_id` / `amount` patterns or Rust regexes), plus `slots.json` bundled in a model package.
- **Multi-intent and multi-segment options**: `multi_intent` filters high-scoring candidates; `multi_segment` splits input into sentences and predicts each segment.

**Honest limitations**: the model is an **intent classifier only** (BERT-family, ONNX opset 18) — there is no joint BIO slot-tagging model. Slots come from configured regex rules (empty array if none configured). `multi_intent` is candidate filtering over classification scores, not a separate multi-label head. `tool` comes from the model package's `tool_map` (see below), not from a runtime registration API.

## Architecture

```mermaid
flowchart LR
  AGENT["Agent application<br/>predict / config / slots"]
  BIN["dx-isd single binary or Docker container<br/>Rust HTTP + ONNX Runtime"]
  EXT["External management system<br/>labeling, datasets, approvals"]
  PY["Embedded Python 3.12 worker (pyo3)<br/>optional training + ONNX export"]
  PKG[("Model packages .tar.gz<br/>model.onnx + tokenizer + labels + tool_map")]

  AGENT -->|"POST /v1/agents/{id}/predict"| BIN
  BIN -->|"intent, confidence, slots, tool, decision"| AGENT
  EXT -->|"push: upload .tar.gz / URL pull / local dir"| BIN
  BIN -->|"pull: GET .../models/{version}/package"| EXT
  BIN <-->|"in-process training (optional)"| PY
  PY -->|"export + hot activate"| PKG
  PKG --> BIN
```

## Quickstart A: Run the single-file binary

1. Download the binary for your platform from [GitHub Releases](https://github.com/lincanyitse/dx-isd-runtime/releases) (`dx-isd-linux-x86_64`, `dx-isd-linux-aarch64`, `dx-isd-macos-arm64`, or `dx-isd-windows-x86_64.exe`) and its `.sha256` / `SHA256SUMS` file.

```bash
sha256sum -c dx-isd-linux-x86_64.sha256
chmod +x dx-isd-linux-x86_64
./dx-isd-linux-x86_64
```

On first launch the binary self-extracts its embedded runtime into a cache directory (`~/.cache/dx-isd/runtime-<hash>` on Linux, `~/Library/Caches/dx-isd/...` on macOS, `%LOCALAPPDATA%\dx-isd\...` on Windows; override with `DX_ISD_RUNTIME_DIR`), then serves on `0.0.0.0:8080` (override with `INFERENCE_ADDR`).

2. Check health and see the expected empty-start prediction:

```bash
curl -s http://127.0.0.1:8080/healthz
# {"status":"ok","model_version":"..."}

curl -s -i -X POST http://127.0.0.1:8080/v1/agents/demo/predict \
  -H 'Content-Type: application/json' -d '{"text":"hello"}'
# HTTP/1.1 503 Service Unavailable
# {"code":"MODEL_NOT_READY","message":"...","request_id":"req-1"}
```

`503 MODEL_NOT_READY` is intentional: no model has been trained or imported yet. Empty or whitespace-only text returns `400 INVALID_ARGUMENT`. Choose either of the following paths to make `predict` succeed.

### Path 1 — configure labels and train in-process (requires Python 3.12 + torch)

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
    {"text": "where is my order", "label": "order.status"},
    {"text": "check order status please", "label": "order.status"},
    {"text": "cancel my order", "label": "order.cancel"},
    {"text": "I want to cancel order", "label": "order.cancel"},
    {"text": "what is the weather", "label": "fallback.unknown"},
    {"text": "tell me a joke", "label": "fallback.unknown"},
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
    print("predict:", call("POST", "/v1/agents/demo/predict", {"text": "cancel my order"})[1])
```

On `succeeded`, the ONNX model is exported and hot-loaded as the agent's active model; `tool` is resolved from `tool_map` (here `cancel_order`) and `slots` uses the configured regex rules. If training is not enabled, the `POST .../training-runs` call returns `503 TRAINER_UNAVAILABLE` — use Path 2 instead.

### Path 2 — import a trained model package

```bash
curl -X POST http://127.0.0.1:8080/v1/agents/demo/models \
  -H 'Content-Type: application/gzip' \
  --data-binary @model-v1.tar.gz

curl -X POST http://127.0.0.1:8080/v1/agents/demo/predict \
  -H 'Content-Type: application/json' -d '{"text":"cancel my order"}'
```

See [Model packages & distribution](#model-packages--distribution) for the required files and all three import modes.

## Quickstart B: Run with Docker

Images are published to GHCR for `linux/amd64` and `linux/arm64`; `:latest` and `:latest-inference` track the newest release.

```bash
# Full image: Rust inference + Python 3.12 + CPU torch + training sources
docker pull ghcr.io/lincanyitse/dx-isd-runtime:latest
docker run -d --name dx-isd -p 8091:8091 -v dxisd-data:/data \
  ghcr.io/lincanyitse/dx-isd-runtime:latest

curl -s http://127.0.0.1:8091/healthz
```

Both images expose `8091`, mount `/data` as the data root, and contain **no business labels, rules, or pre-trained models** — `predict` returns `503 MODEL_NOT_READY` until you import a model or trigger training. Use the lightweight inference image when you only distribute externally trained models:

```bash
docker pull ghcr.io/lincanyitse/dx-isd-runtime:latest-inference
docker run -d --name dx-isd-infer -p 8091:8091 -v dxisd-data:/data \
  ghcr.io/lincanyitse/dx-isd-runtime:latest-inference
```

The `-inference` image has no `torch`, so training endpoints return `503 TRAINER_UNAVAILABLE`, while model import, download, activation, and inference work normally.

## Model packages & distribution

A `.tar.gz` package (or local model directory) has these files at its root:

| File | Required | Meaning |
| --- | --- | --- |
| `model.onnx` | yes | ONNX intent classifier (opset 18, inputs `input_ids` / `attention_mask` / `token_type_ids`, output `logits`) |
| `tokenizer.json` | yes | HuggingFace tokenizer |
| `labels.json` | yes | `{"version":"1","intents":[{"id":"...","tool":"..."}]}` (or a plain array of strings); order defines class indices |
| `model.onnx.data` | if produced | External ONNX data file; must accompany `model.onnx` |
| `manifest.json` | no | Includes `version`, `intents`, `metrics`, optional `tool_map` |
| `tool_map.json` | no | `intent → tool` mapping |
| `preprocess.json` | no | Preprocessing config |
| `slots.json` | no | Slot regex rules, loaded as the agent's slot rules on activation |

**`tool` resolution priority** (highest first): `tool_map.json` > `tool` field in `labels.json` > `manifest.json.tool_map` > fallback (non-`fallback.*` intents replace `.` with `_`, e.g. `weather.query` → `weather_query`; `fallback.*` → `null`).

Three import modes on `POST /v1/agents/{id}/models` (`activate` defaults to `true`; `activate=false` registers only and returns `201`):

```bash
# 1. Local directory (requires version)
curl -X POST http://127.0.0.1:8080/v1/agents/demo/models \
  -H 'Content-Type: application/json' \
  -d '{"model_dir":"/srv/models/intent-v1","version":"intent-v1"}'

# 2. URL pull (optional sha256, version, activate)
curl -X POST http://127.0.0.1:8080/v1/agents/demo/models \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://models.example.org/intent-v1.tar.gz","sha256":"<hex>","version":"intent-v1"}'

# 3. Direct .tar.gz upload (query params: version?, activate?, sha256?)
curl -X POST 'http://127.0.0.1:8080/v1/agents/demo/models?activate=true' \
  -H 'Content-Type: application/gzip' --data-binary @intent-v1.tar.gz
```

Download a registered version to push to an external manager or another runtime node:

```bash
curl -o intent-v1.tar.gz \
  http://127.0.0.1:8080/v1/agents/demo/models/intent-v1/package

# On another node:
curl -X POST http://<other-node>:8080/v1/agents/demo/models \
  -H 'Content-Type: application/gzip' --data-binary @intent-v1.tar.gz

# Roll back / switch active version:
curl -X POST http://127.0.0.1:8080/v1/agents/demo/models/intent-v1/activate
```

`GET /v1/agents/{id}/models` returns `{"items":[ModelRecord],"active_model_version":"..."}`. Active models are restored from disk on restart.

## Enabling embedded training

The single-file binary already embeds the CPython 3.12 runtime and standard library, **but not PyTorch or the training packages** (they are hundreds of MB). Training is auto-enabled when a Python 3.12 `site-packages` containing `torch` / `transformers` is found. Two ways to provide it:

```bash
# One-shot setup with the bundled helper (downloads uv, creates Python 3.12 train-venv,
# installs CPU torch + requirements; no CPython compilation).
python tools/setup_trainer_env.py [--dir <runtime-cache-dir>] [--mirror <pypi-mirror>] [--torch-index <torch-index>]

# If --dir points at the runtime directory extracted by the single-file binary,
# restart the binary — train-venv is auto-detected and no env vars are needed.
# Otherwise point explicitly at the site-packages:
INFERENCE_PYTHON_SITE=/path/to/train-venv/lib/python3.12/site-packages ./dx-isd-linux-x86_64
```

Manual source builds can also set `INFERENCE_TRAINING_SRC` (path to `training/src`) and `INFERENCE_PYTHON_HOME` (defaults to `PYTHONHOME`). Without a usable trainer, `POST /v1/agents/{id}/training-runs` returns `503 TRAINER_UNAVAILABLE`.

## HTTP API summary

All endpoints below are implemented by this binary; the authoritative schema is [`contracts/single-program.openapi.yaml`](contracts/single-program.openapi.yaml).

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | `{"status":"ok","model_version":"..."}` |
| `GET` | `/metrics` | Prometheus text metrics |
| `POST` | `/v1/agents/{id}/predict` | Intent + confidence + candidates + slots + decision + tool; optional `model_version` selects a specific registered model version (404 `MODEL_VERSION_NOT_FOUND` if unknown) |
| `POST` | `/v1/config` | Hot-update `accept_threshold` and `margin_threshold` |
| `PUT` | `/v1/agents/{id}/labels` | Save local label table (used by later training runs if they omit `labels`) |
| `GET` | `/v1/agents/{id}/slots` | Read slot regex rules |
| `PUT` | `/v1/agents/{id}/slots` | Configure slot regex rules |
| `POST` | `/v1/agents/{id}/samples` | Append `{"samples":[{"text","label"}]}` to local `samples.jsonl` (JSON request, not NDJSON) |
| `POST` | `/v1/agents/{id}/training-runs` | Enqueue in-process training → `202 TrainingRun` (`queued\|running\|succeeded\|failed`) |
| `GET` | `/v1/agents/{id}/training-runs` | List training runs (`{"items":[...]}`) |
| `GET` | `/v1/training-runs/{run_id}` | Get run status, metrics, error |
| `GET` | `/v1/agents/{id}/models` | List registered versions + `active_model_version` |
| `POST` | `/v1/agents/{id}/models` | Import via `model_dir`, `url`, or raw `application/gzip` upload |
| `POST` | `/v1/agents/{id}/models/{version}/activate` | Hot-switch / roll back active version |
| `GET` | `/v1/agents/{id}/models/{version}/package` | Download `.tar.gz` model package |

Errors use `{"code","message","request_id"}`; `x-request-id` is also returned on every response. For the separate external management API (sample pool, labeling, dataset versions, release approvals), see [`contracts/datamanage.openapi.yaml`](contracts/datamanage.openapi.yaml) — it is **not** served by this binary.

### Key environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `INFERENCE_ADDR` | `0.0.0.0:8080` | Listen address |
| `INFERENCE_MODEL_DIR` | `exports/latest` | Used as default model **only if `model.onnx` exists there** |
| `INFERENCE_DATA_ROOT` | `target/agent-data` | Per-agent samples, slots, models and training runs |
| `INFERENCE_ORT_DYLIB` | platform default | Explicit `libonnxruntime` path |
| `INFERENCE_TRAINING_SRC` | unset | Enables embedded Python trainer when set |
| `INFERENCE_PYTHON_SITE` | unset | site-packages with `torch` / `transformers` |
| `INFERENCE_PYTHON_HOME` | `PYTHONHOME` | CPython home for embedded Python |
| `INFERENCE_HF_HOME` | `target/hf-cache` | HuggingFace cache / pretrained model download dir |
| `INFERENCE_ACCEPT_THRESHOLD` | `0.85` | Minimum confidence for `accept` |
| `INFERENCE_MARGIN_THRESHOLD` | `0.10` | Minimum top1−top2 gap; smaller → `clarify` |
| `INFERENCE_TOP_K` | `3` | Default number of candidates (1–10) |
| `INFERENCE_MODEL_CACHE_MAX` | `8` | LRU cache size for non-active models loaded via `predict`'s `model_version` parameter |
| `INFERENCE_MAX_BODY_BYTES` | `8388608` (8 MB) | JSON body limit (model package import has a separate 2 GB limit) |

## Deploy on a server with systemd

A source-based Linux deployment is also provided (`make package` builds a tar.gz with the binary, `libonnxruntime.so`, training sources, and deployment scripts; `make deploy` copies it and runs the idempotent `deploy/deploy.sh` over SSH, then checks `/healthz`). The systemd service listens on `8091` with `/opt/dx-isd` as its install root.

```bash
make package MODEL_VERSION=v0.1.0
make deploy HOST=203.0.113.10 USER=root DEST=/opt/dx-isd SERVICE_PORT=8091

# On the target host:
systemctl status dx-isd
journalctl -u dx-isd -f
```

`203.0.113.10` is an RFC 5737 documentation address — substitute your own host. `PIP_INDEX`, `TORCH_INDEX`, `HF_ENDPOINT`, and `ORT_SO` can be overridden to match your network.

> **Security**: the HTTP API has **no built-in authentication or TLS**. Bind it to a private network or place an authenticating reverse proxy in front of it; never expose an unauthenticated port to the public Internet. See [SECURITY.md](SECURITY.md).

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup (Python 3.12, Rust stable, `tools/fetch_ort.py`), quality gates (`make check` / `make lint` / `make test` / `make contract-check`), contract synchronization rules, and the pre-publish privacy check. Background and design notes (in Chinese) are in [`docs/`](docs/).

## License

MIT — see [LICENSE](LICENSE).
