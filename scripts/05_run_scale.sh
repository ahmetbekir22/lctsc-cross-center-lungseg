#!/usr/bin/env bash
# Extension E4 (in-plane scale, docs/extension_plan.md):
#   1. spacing-normalized preprocessing (data/processed_spacing), if not done yet
#   2. train model D (random zoom augmentation) for every seed
#   3. evaluate D, and C/E = the main-study A/B checkpoints on spacing-normalized inputs
#      (all train/val patients already have the target spacing, so C/E training = A/B training)
#   4. H7-H9 analysis -> results/scale/, figures/scale/
#
#   bash scripts/05_run_scale.sh               # local (.venv)
#   PY=python bash scripts/05_run_scale.sh     # other environment
#
# Resumable like 04_run_all.sh: finished runs (meta.json) are skipped. Logs: runs/scale_zoom/logs/
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
ZOOM=configs/scale_zoom.yaml
SPACING=configs/scale_spacing.yaml

# macOS: keep the machine awake while this script runs (lid must stay open / on power).
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -i -w $$ &
fi

if [ -n "$(git status --porcelain -- src configs scripts splits 2>/dev/null)" ]; then
  echo "WARNING: uncommitted changes in src/configs/scripts/splits; runs will be marked git_dirty."
fi

PROCESSED=$($PY -c "from lctsc.config import load_config; print(load_config('$SPACING')['paths']['processed_dir'])")
if [ "$(ls "$PROCESSED"/*.npz 2>/dev/null | wc -l)" -ne 36 ]; then
  echo "== $(date '+%F %T') spacing-normalized preprocessing -> $PROCESSED"
  $PY scripts/01_preprocess.py --config "$SPACING"
fi

RUNS_DIR=$($PY -c "from lctsc.config import load_config; print(load_config('$ZOOM')['evaluate']['runs_dir'])")
SEEDS=$($PY -c "from lctsc.config import load_config; print(' '.join(map(str, load_config('$ZOOM')['train']['seeds'])))")
mkdir -p "$RUNS_DIR/logs"

for seed in $SEEDS; do
  name="D_zoom_s${seed}"
  if [ -f "$RUNS_DIR/$name/meta.json" ]; then
    echo "== $name already finished, skipping"
    continue
  fi
  echo "== $(date '+%F %T') training $name"
  $PY -m lctsc.train --config "$ZOOM" --aug zoom --seed "$seed" 2>&1 | tee "$RUNS_DIR/logs/$name.log"
done

echo "== $(date '+%F %T') evaluating D"
$PY -m lctsc.evaluate --config "$ZOOM" 2>&1 | tee "$RUNS_DIR/logs/evaluate.log"
echo "== $(date '+%F %T') evaluating C and E (A/B checkpoints, spacing-normalized inputs)"
$PY -m lctsc.evaluate --config "$SPACING" 2>&1 | tee "$RUNS_DIR/logs/evaluate_spacing.log"
echo "== $(date '+%F %T') H7-H9 analysis"
$PY -m lctsc.scale_compare 2>&1 | tee "$RUNS_DIR/logs/scale_compare.log"
echo "== $(date '+%F %T') all done"
