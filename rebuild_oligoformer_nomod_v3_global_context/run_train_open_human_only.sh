#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MERGE_ROOT="${MERGE_ROOT:-/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1}"
CONDA_ENV="${CONDA_ENV:-torch}"

ORIGINAL_SPLIT_DIR="${ORIGINAL_SPLIT_DIR:-$ROOT/../sirna_infer_bundle_20260306_104655/data/splits}"
FILTERED_SPLIT_DIR="${FILTERED_SPLIT_DIR:-$MERGE_ROOT/outputs/training_splits_open_human_only_v1}"

DERIVED_DIR="${DERIVED_DIR:-$ROOT/data/derived_rnafm_open_humanonly1}"
FEATURE_DIR="${FEATURE_DIR:-$ROOT/data/features/rnafm_open_humanonly1}"
RUN_ROOT="${RUN_ROOT:-$ROOT/outputs/global_context_open_humanonly_dual_seed_v1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs_open_humanonly1}"

echo "== Build open-only human-only training splits =="
echo "ORIGINAL_SPLIT_DIR=$ORIGINAL_SPLIT_DIR"
echo "FILTERED_SPLIT_DIR=$FILTERED_SPLIT_DIR"

conda run --no-capture-output -n "$CONDA_ENV" python "$MERGE_ROOT/build_open_filtered_splits.py" \
  --original-split-dir "$ORIGINAL_SPLIT_DIR" \
  --output-dir "$FILTERED_SPLIT_DIR" \
  --global-filter-profile human_all

echo
echo "== Launch training with open-only human-only data =="

DATA_DIR="$FILTERED_SPLIT_DIR" \
DERIVED_DIR="$DERIVED_DIR" \
FEATURE_DIR="$FEATURE_DIR" \
RUN_ROOT="$RUN_ROOT" \
LOG_DIR="$LOG_DIR" \
bash "$ROOT/run_train.sh" "$@"
