#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME="${ENV_NAME:-model}"

OUT_DIR="${OUT_DIR:-$ROOT/data/features/rnafm}"
WEIGHT="${WEIGHT:-$ROOT/data/cache/torch/hub/checkpoints/file_mRNA-FM_pretrained.pth}"

INPUT_DIR="${INPUT_DIR:-$ROOT/data/splits}"
SPLITS="${SPLITS:-train val test}"

MRNA_COL="${MRNA_COL:-gene_target_seq}"
ALIGN_SIRNA_COL="${ALIGN_SIRNA_COL:-siRNA_antisense_seq}"
ALIGN_FALLBACK_COL="${ALIGN_FALLBACK_COL:-siRNA_sense_seq}"

MAX_MISMATCH="${MAX_MISMATCH:-1}"
MRNA_WINDOW="${MRNA_WINDOW:-100}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-64}"

OVERWRITE_FLAG=""
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  OVERWRITE_FLAG="--overwrite"
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH"
  exit 1
fi

if [[ ! -f "$WEIGHT" ]]; then
  echo "weight file not found: $WEIGHT"
  exit 1
fi

if [[ "$DEVICE" == "cuda" ]]; then
  if ! conda run -n "$ENV_NAME" python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    echo "cuda unavailable in env '$ENV_NAME', fallback to cpu"
    DEVICE="cpu"
  fi
fi

for split in $SPLITS; do
  INPUT="$INPUT_DIR/siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.${split}.csv"
  if [[ ! -f "$INPUT" ]]; then
    echo "input file not found: $INPUT"
    exit 1
  fi

  conda run -n "$ENV_NAME" python "$ROOT/scripts/extract_rnafm_features.py" \
    --input "$INPUT" \
    --output-dir "$OUT_DIR" \
    --seq-cols "" \
    --mrna-col "$MRNA_COL" \
    --align-sirna-col "$ALIGN_SIRNA_COL" \
    --align-fallback-col "$ALIGN_FALLBACK_COL" \
    --max-mismatch "$MAX_MISMATCH" \
    --mrna-window "$MRNA_WINDOW" \
    --mrna-model mrnafm \
    --mrna-model-path "$WEIGHT" \
    --batch-size "$BATCH_SIZE" \
    --device "$DEVICE" \
    $OVERWRITE_FLAG
done

echo "done"
