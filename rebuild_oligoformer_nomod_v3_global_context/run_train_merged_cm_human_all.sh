#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MERGE_ROOT="${MERGE_ROOT:-/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1}"
CONDA_ENV="${CONDA_ENV:-torch}"

MERGED_CSV="${MERGED_CSV:-$MERGE_ROOT/outputs/gggenome_fill_v3/merged_step2_with_gggenome_gene_target_seq.csv}"
ORIGINAL_SPLIT_DIR="${ORIGINAL_SPLIT_DIR:-$ROOT/../sirna_infer_bundle_20260306_104655/data/splits}"
MERGED_SPLIT_DIR="${MERGED_SPLIT_DIR:-$MERGE_ROOT/outputs/training_splits_human_all_v1}"

DERIVED_DIR="${DERIVED_DIR:-$ROOT/data/derived_rnafm_globalctx_cm_humanall1}"
FEATURE_DIR="${FEATURE_DIR:-$ROOT/data/features/rnafm_globalctx_cm_humanall1}"
RUN_ROOT="${RUN_ROOT:-$ROOT/outputs/global_context_cm_humanall_dual_seed_v1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs_cm_humanall1}"

echo "== Build human-only merged training splits =="
echo "MERGED_CSV=$MERGED_CSV"
echo "ORIGINAL_SPLIT_DIR=$ORIGINAL_SPLIT_DIR"
echo "MERGED_SPLIT_DIR=$MERGED_SPLIT_DIR"

conda run --no-capture-output -n "$CONDA_ENV" python "$MERGE_ROOT/build_training_splits_from_merged.py" \
  --merged-csv "$MERGED_CSV" \
  --original-split-dir "$ORIGINAL_SPLIT_DIR" \
  --output-dir "$MERGED_SPLIT_DIR" \
  --global-filter-profile human_all \
  --cm-filter-profile all_nonleaking

echo
echo "== Launch training with human-only merged data =="

DATA_DIR="$MERGED_SPLIT_DIR" \
DERIVED_DIR="$DERIVED_DIR" \
FEATURE_DIR="$FEATURE_DIR" \
RUN_ROOT="$RUN_ROOT" \
LOG_DIR="$LOG_DIR" \
bash "$ROOT/run_train.sh" "$@"
