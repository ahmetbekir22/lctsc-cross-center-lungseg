#!/usr/bin/env bash
# Stage 4: train A (baseline) and B (intensity aug) for every seed in configs/default.yaml,
# then evaluate all runs on the internal test set and S3, then write tables and figures.
#
#   bash scripts/04_run_all.sh                # local (.venv)
#   PY=python bash scripts/04_run_all.sh      # Colab / other environment
#   CONFIG=path/to.yaml bash scripts/04_run_all.sh   # other config (e.g. pipeline test)
#
# Resumable: finished runs (runs/<name>/meta.json) are skipped, an interrupted run restarts
# from epoch 1. Seeds are interleaved (A_s0, B_s0, A_s1, ...) so a stopped job still leaves
# complete A/B pairs. Logs: runs/logs/<name>.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
CONFIG="${CONFIG:-configs/default.yaml}"

# macOS: keep the machine awake while this script runs (lid must stay open / on power).
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -i -w $$ &
fi

if [ -n "$(git status --porcelain -- src configs scripts splits 2>/dev/null)" ]; then
  echo "WARNING: uncommitted changes in src/configs/scripts/splits; runs will be marked git_dirty."
fi

RUNS_DIR=$($PY -c "from lctsc.config import load_config; print(load_config('$CONFIG')['evaluate']['runs_dir'])")
SEEDS=$($PY -c "from lctsc.config import load_config; print(' '.join(map(str, load_config('$CONFIG')['train']['seeds'])))")
mkdir -p "$RUNS_DIR/logs"

for seed in $SEEDS; do
  for aug in none intensity; do
    case $aug in none) model=A_baseline ;; intensity) model=B_intensity ;; esac
    name="${model}_s${seed}"
    if [ -f "$RUNS_DIR/$name/meta.json" ]; then
      echo "== $name already finished, skipping"
      continue
    fi
    echo "== $(date '+%F %T') training $name"
    $PY -m lctsc.train --config "$CONFIG" --aug "$aug" --seed "$seed" 2>&1 | tee "$RUNS_DIR/logs/$name.log"
  done
done

echo "== $(date '+%F %T') evaluating"
$PY -m lctsc.evaluate --config "$CONFIG" 2>&1 | tee "$RUNS_DIR/logs/evaluate.log"
echo "== $(date '+%F %T') summarizing"
$PY -m lctsc.summarize --config "$CONFIG" 2>&1 | tee "$RUNS_DIR/logs/summarize.log"
echo "== $(date '+%F %T') all done"
