#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash measure.sh <path-to-operator-benchmark-v2> <output-dir>"
  exit 1
fi

KIT_DIR="$(cd "$1" && pwd)"
OUT_DIR="$2"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"

mkdir -p "$OUT_DIR"

if ! ls "$REPO_DIR"/cy_kernels*.so >/dev/null 2>&1; then
  (cd "$REPO_DIR" && "$PYTHON_BIN" build_cy.py build_ext --inplace)
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

"$PYTHON_BIN" "$KIT_DIR/benchmark.py" \
  --method cd-pk-sos-mp2 \
  --adapter "$REPO_DIR/adapter.py" \
  --output "$OUT_DIR/observations.json"

"$PYTHON_BIN" "$KIT_DIR/scale.py" \
  --method cd-pk-sos-mp2 \
  --adapter "$REPO_DIR/adapter.py" \
  --formal "$REPO_DIR/formal.json" \
  --input "$OUT_DIR/observations.json" \
  --output "$OUT_DIR/scale-observations.json"

node "$KIT_DIR/report.mjs" "$OUT_DIR/scale-observations.json" > "$OUT_DIR/report.json"
"$PYTHON_BIN" "$KIT_DIR/check_reference.py" "$OUT_DIR/observations.json"
