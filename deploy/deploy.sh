#!/usr/bin/env bash
# 幂等部署 dx-isd 单一程序（在目标机执行）。
# 用法：sudo bash deploy/deploy.sh [DEST=/opt/dx-isd] [PORT=8091]
# 也可在 Makefile 的 `make deploy` 中通过 scp 包 + ssh 自动调用。
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-${DEST:-/opt/dx-isd}}"
PORT="${2:-${SERVICE_PORT:-8091}}"
SERVICE_NAME="${SERVICE_NAME:-dx-isd}"
RUN_USER="${RUN_USER:-dx-isd}"
PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "deploy.sh must run as root (or via sudo)" >&2
  exit 1
fi

mkdir -p "$DEST/bin" "$DEST/lib" "$DEST/src" "$DEST/data" "$DEST/hf-cache" "$DEST/exports"

# 1. 同步 Python 训练包与资产
rm -rf "$DEST/src/intent_training"
cp -r "$PKG_DIR/src/intent_training" "$DEST/src/"
if [[ -f "$PKG_DIR/training/requirements.txt" ]]; then
  cp "$PKG_DIR/training/requirements.txt" "$DEST/requirements.txt"
else
  cp "$PKG_DIR/requirements.txt" "$DEST/requirements.txt"
fi
mkdir -p "$DEST/contracts"
cp "$PKG_DIR/contracts/"* "$DEST/contracts/" 2>/dev/null || true

# 保留目标机已有的 HF_ENDPOINT 配置（如内网镜像），否则使用官方源
HF_ENDPOINT="${HF_ENDPOINT:-}"
if [[ -z "$HF_ENDPOINT" && -f /etc/systemd/system/${SERVICE_NAME}.service ]]; then
  HF_ENDPOINT="$(sed -n 's/^Environment=HF_ENDPOINT=//p' /etc/systemd/system/${SERVICE_NAME}.service | head -n1 || true)"
fi
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

# 2. Python 环境（PYTHONHOME 优先沿用已有配置，避免破坏现有嵌入式解释器）
VENV_DIR="${VENV_DIR:-$DEST/venv}"
PYTHONHOME_DIR="${PYTHONHOME_DIR:-}"
if [[ -z "$PYTHONHOME_DIR" && -f /etc/systemd/system/${SERVICE_NAME}.service ]]; then
  PYTHONHOME_DIR="$(sed -n 's/^Environment=PYTHONHOME=//p' /etc/systemd/system/${SERVICE_NAME}.service | head -n1 || true)"
fi
if [[ -z "$PYTHONHOME_DIR" ]]; then
  if [[ -f "$DEST/python-path" ]]; then
    BASE_PY="$(cat "$DEST/python-path")"
    PYTHONHOME_DIR="$("$BASE_PY" -c 'import sys; print(sys.base_prefix)' 2>/dev/null || true)"
  fi
fi
if [[ -z "$PYTHONHOME_DIR" || ! -d "$PYTHONHOME_DIR/lib" ]]; then
  BASE_PY="${BASE_PY:-$(command -v python3.12 || true)}"
  if [[ -z "$BASE_PY" ]] && command -v uv >/dev/null 2>&1; then
    BASE_PY="$(uv python find 3.12 2>/dev/null || true)"
  fi
  [[ -n "$BASE_PY" ]] || { echo "cannot find python3.12; set PYTHONHOME_DIR or install python3.12" >&2; exit 1; }
  PYTHONHOME_DIR="$("$BASE_PY" -c 'import sys; print(sys.base_prefix)')"
fi
BASE_PY="$PYTHONHOME_DIR/bin/python3.12"
[[ -x "$BASE_PY" ]] || BASE_PY="$PYTHONHOME_DIR/bin/python3"
[[ -x "$BASE_PY" ]] || { echo "python binary not found under $PYTHONHOME_DIR" >&2; exit 1; }

NEED_PIP=0
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "creating venv at $VENV_DIR ..."
  "$BASE_PY" -m venv "$VENV_DIR"
  NEED_PIP=1
fi
PY_SITE="$("$VENV_DIR/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
if [[ "$NEED_PIP" -eq 1 ]] || ! "$VENV_DIR/bin/python" -c 'import torch, transformers, datasets, accelerate, sklearn, onnx' 2>/dev/null; then
  echo "installing python deps into $VENV_DIR (CPU torch from $TORCH_INDEX) ..."
  if command -v uv >/dev/null 2>&1; then
    UV_PYTHON="$VENV_DIR/bin/python" uv pip install --python "$VENV_DIR/bin/python" \
      --index-url "$TORCH_INDEX" "torch>=2.4"
    UV_PYTHON="$VENV_DIR/bin/python" uv pip install --python "$VENV_DIR/bin/python" \
      --default-index "$PIP_INDEX" -r "$DEST/requirements.txt"
  else
    "$VENV_DIR/bin/python" -m pip install --upgrade pip -i "$PIP_INDEX"
    "$VENV_DIR/bin/python" -m pip install --index-url "$TORCH_INDEX" "torch>=2.4"
    "$VENV_DIR/bin/python" -m pip install -i "$PIP_INDEX" -r "$DEST/requirements.txt"
  fi
fi

# 3. 停服替换二进制，避免 Text file busy
systemctl stop "$SERVICE_NAME" 2>/dev/null || true
install -m 0755 "$PKG_DIR/bin/intent-inference" "$DEST/bin/intent-inference.new"
mv -f "$DEST/bin/intent-inference.new" "$DEST/bin/intent-inference"
if [[ -f "$PKG_DIR/bin/lib/libonnxruntime.so" ]]; then
  install -D -m 0755 "$PKG_DIR/bin/lib/libonnxruntime.so" "$DEST/bin/lib/libonnxruntime.so"
  install -D -m 0755 "$PKG_DIR/bin/lib/libonnxruntime.so" "$DEST/lib/libonnxruntime.so"
fi

# 4. systemd unit（LD_LIBRARY_PATH 同时包含 python lib 与 bin/lib）
cat >"/etc/systemd/system/${SERVICE_NAME}.service" <<EOF
[Unit]
Description=dx-isd Intent & Slot Detector (single-process: Rust inference + embedded Python training)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_USER}
WorkingDirectory=${DEST}
Environment=PYTHONHOME=${PYTHONHOME_DIR}
Environment=LD_LIBRARY_PATH=${PYTHONHOME_DIR}/lib:${DEST}/bin/lib:${DEST}/lib
Environment=INFERENCE_ADDR=0.0.0.0:${PORT}
Environment=INFERENCE_DATA_ROOT=${DEST}/data
Environment=INFERENCE_TRAINING_SRC=${DEST}/src
Environment=INFERENCE_PYTHON_SITE=${PY_SITE}
Environment=INFERENCE_HF_HOME=${DEST}/hf-cache
Environment=HF_ENDPOINT=${HF_ENDPOINT}
Environment=INFERENCE_INTRA_THREADS=4
ExecStart=${DEST}/bin/intent-inference
Restart=on-failure
RestartSec=3
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
EOF

id "$RUN_USER" >/dev/null 2>&1 || useradd --system --shell /usr/sbin/nologin --home "$DEST" "$RUN_USER"
chown -R "$RUN_USER:$RUN_USER" "$DEST/bin" "$DEST/lib" "$DEST/src" "$DEST/data" "$DEST/hf-cache" "$DEST/exports" "$DEST/contracts"
chmod 0755 "$DEST"

systemctl daemon-reload
systemctl enable "$SERVICE_NAME" >/dev/null 2>&1 || true
systemctl restart "$SERVICE_NAME"

for i in $(seq 1 30); do
  if bash "$PKG_DIR/deploy/healthcheck.sh" "http://127.0.0.1:${PORT}" >/dev/null 2>&1; then
    bash "$PKG_DIR/deploy/healthcheck.sh" "http://127.0.0.1:${PORT}"
    systemctl is-active "$SERVICE_NAME"
    exit 0
  fi
  sleep 2
done

echo "service failed to become healthy on port ${PORT}; last 60 journal lines:" >&2
journalctl -u "$SERVICE_NAME" -n 60 --no-pager >&2 || true
exit 1
