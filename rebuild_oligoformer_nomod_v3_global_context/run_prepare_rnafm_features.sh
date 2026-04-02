#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CONDA_ENV="${CONDA_ENV:-torch}"
DATA_DIR="${DATA_DIR:-$ROOT/../sirna_infer_bundle_20260306_104655/data/splits}"
DERIVED_DIR="${DERIVED_DIR:-$ROOT/data/derived_rnafm_globalctx1}"
FEATURE_DIR="${FEATURE_DIR:-$ROOT/data/features/rnafm_globalctx1}"
RNAFM_ROOT="${RNAFM_ROOT:-/data/design/siRNA/OligoFormer/RNA-FM}"
MODEL_PATH="${MODEL_PATH:-/data/design/siRNA/OligoFormer/RNA-FM/redevelop/pretrained/RNA-FM_pretrained.pth}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-128}"
GUIDE_LEN="${GUIDE_LEN:-24}"
WINDOW_FLANK="${WINDOW_FLANK:-0}"

mkdir -p "$DERIVED_DIR" "$FEATURE_DIR"

conda run --no-capture-output -n "$CONDA_ENV" python "$ROOT/scripts/prepare_rnafm_inputs.py" \
  --data-dir "$DATA_DIR" \
  --output-dir "$DERIVED_DIR" \
  --guide-len "$GUIDE_LEN" \
  --window-flank "$WINDOW_FLANK" \
  "$@"

for split in train val test; do
  input_csv="$DERIVED_DIR/siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.${split}.oligoformer_inputs.csv"
  conda run --no-capture-output -n "$CONDA_ENV" python "$ROOT/scripts/extract_rnafm_token128.py" \
    --input "$input_csv" \
    --output-dir "$FEATURE_DIR" \
    --seq-cols "guide_seq,target_window" \
    --id-col id \
    --device "$DEVICE" \
    --batch-size "$BATCH_SIZE" \
    --rnafm-root "$RNAFM_ROOT" \
    --model-path "$MODEL_PATH"
  conda run --no-capture-output -n "$CONDA_ENV" python "$ROOT/scripts/extract_rnafm_transcript_pooled.py" \
    --input "$input_csv" \
    --output-dir "$FEATURE_DIR" \
    --seq-col transcript_seq \
    --id-col id \
    --device "$DEVICE" \
    --batch-size 16 \
    --rnafm-root "$RNAFM_ROOT" \
    --model-path "$MODEL_PATH"
done
