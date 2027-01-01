#!/usr/bin/env bash
# 在本机（Linux）用源码构建核心二进制并调用 deploy.sh 更新部署。
# 用法：sudo bash deploy/update-local.sh [源码目录=.]
set -euo pipefail

REPO_DIR="$(cd "${1:-.}" && pwd)"
DEST="${DEST:-/opt/dx-isd}"
PORT="${SERVICE_PORT:-8091}"

if [[ -n "${CARGO_HOME:-}" ]]; then
  export PATH="$CARGO_HOME/bin:$PATH"
fi

if [[ -z "${PYO3_PYTHON:-}" ]]; then
  PYO3_PYTHON="$(command -v python3.12 || command -v python3 || true)"
fi
export PYO3_PYTHON

cd "$REPO_DIR"
python3 tools/fetch_ort.py --platform linux-x64 --out inference/lib
(cd inference && cargo build --release)

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/bin/lib" "$STAGE/src" "$STAGE/deploy" "$STAGE/contracts"
cp inference/target/release/intent-inference "$STAGE/bin/"
cp inference/lib/libonnxruntime.so "$STAGE/bin/lib/"
cp -r training/src/intent_training "$STAGE/src/"
cp training/requirements.txt "$STAGE/"
cp contracts/single-program.openapi.yaml contracts/datamanage.openapi.yaml "$STAGE/contracts/"
cp deploy/deploy.sh deploy/healthcheck.sh "$STAGE/deploy/"

bash "$STAGE/deploy/deploy.sh" "$DEST" "$PORT"
