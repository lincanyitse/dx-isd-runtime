#!/usr/bin/env bash
# 用法：healthcheck.sh [http://host:port | port]，默认 http://127.0.0.1:8091
set -euo pipefail

TARGET="${1:-http://127.0.0.1:8091}"
if [[ "$TARGET" =~ ^[0-9]+$ ]]; then
  TARGET="http://127.0.0.1:${TARGET}"
fi
URL="${TARGET%/}/healthz"

BODY="$(curl -fsS --max-time 5 "$URL")" || { echo "healthcheck failed: cannot reach $URL" >&2; exit 1; }
if [[ "$BODY" != *'"status":"ok"'* ]]; then
  echo "healthcheck failed: unexpected body from $URL: $BODY" >&2
  exit 1
fi
echo "healthcheck OK ($URL): $BODY"
