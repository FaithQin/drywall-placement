#!/usr/bin/env bash
# Run the whole pipeline in order and stop at the first error.
# Usage: scripts/run_all.sh [--quick] [--out-root DIR]
# Set PYTHON to choose the interpreter (default: python).
set -euo pipefail

PYTHON="${PYTHON:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for step in 01_collect_demos 02_train_bc 03_collect_offline 04_train_iql 05_evaluate 06_make_figures 07_supplementary; do
    echo "== $step"
    start=$SECONDS
    "$PYTHON" "$HERE/$step.py" "$@"
    echo "== $step done in $((SECONDS - start)) s"
done
