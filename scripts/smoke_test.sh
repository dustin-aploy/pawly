#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

trap 'rm -rf "${ROOT_DIR}/examples/.pawly"' EXIT

export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1

echo "[pawly] 1/4 Validating examples/pawly.yaml..."
python3 -m pawly register --config examples/pawly.yaml --json

echo "[pawly] 2/4 Checking built-in BYOM model catalog..."
python3 -m pawly models >/dev/null

echo "[pawly] 3/4 Testing CLI validate/doctor..."
python3 -m pawly doctor --config examples/pawly.yaml

echo "[pawly] 4/4 Running unified SDK pytest suite..."
python3 -m pytest -p no:cacheprovider -q tests

echo "[pawly] smoke test complete"
