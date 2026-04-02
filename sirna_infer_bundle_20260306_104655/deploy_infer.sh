#!/usr/bin/env bash
set -euo pipefail

# 用途：
# 1) 基于输入 CSV 提取 RNA-FM/mRNA-FM 特征
# 2) 调用最终模型输出 y_pred（活性相关预测值）
#
# 使用示例：
#   bash deploy_infer.sh
#   INPUT_CSV=/path/to/new_batch.csv OUTPUT_CSV=/tmp/pred.csv bash deploy_infer.sh

ROOT="$(cd "$(dirname "$0")" && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
INPUT_CSV="${INPUT_CSV:-$ROOT/data/inference/input_example.csv}"
FEATURE_DIR="${FEATURE_DIR:-$ROOT/data/features/rnafm}"
MODEL_DIR="${MODEL_DIR:-$ROOT/outputs/final_confirm_b_s42_r1}"
OUTPUT_CSV="${OUTPUT_CSV:-$ROOT/outputs/inference/input_example_predictions.csv}"

DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PRED_BATCH_SIZE="${PRED_BATCH_SIZE:-512}"
SKIP_EXTRACT="${SKIP_EXTRACT:-0}"

# 特征提取参数（默认与训练/推理脚本一致）
ID_COL="${ID_COL:-id}"
SEQ_COLS="${SEQ_COLS:-siRNA_sense_seq,siRNA_antisense_seq}"
MRNA_COL="${MRNA_COL:-gene_target_seq}"
ALIGN_SIRNA_COL="${ALIGN_SIRNA_COL:-siRNA_antisense_seq}"
ALIGN_FALLBACK_COL="${ALIGN_FALLBACK_COL:-siRNA_sense_seq}"
MRNA_WINDOW="${MRNA_WINDOW:-100}"
MAX_MISMATCH="${MAX_MISMATCH:-1}"
MRNA_MODEL="${MRNA_MODEL:-mrnafm}"
MRNA_MODEL_PATH="${MRNA_MODEL_PATH:-$ROOT/data/cache/torch/hub/checkpoints/file_mRNA-FM_pretrained.pth}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "python not found: $PYTHON_BIN"
  exit 1
fi

if [[ ! -f "$INPUT_CSV" ]]; then
  echo "input csv not found: $INPUT_CSV"
  exit 1
fi

if [[ ! -f "$MODEL_DIR/metrics.json" ]]; then
  echo "metrics.json not found in model dir: $MODEL_DIR"
  exit 1
fi

if [[ -z "$(find "$MODEL_DIR" -maxdepth 1 -name 'r*_f*.best.pt' -print -quit)" ]]; then
  echo "no checkpoint matched r*_f*.best.pt in: $MODEL_DIR"
  exit 1
fi

mkdir -p "$FEATURE_DIR" "$(dirname "$OUTPUT_CSV")"

# 如果请求 cuda 但不可用，自动退回 cpu
if [[ "$DEVICE" == cuda* ]]; then
  if ! "$PYTHON_BIN" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    echo "cuda unavailable, fallback to cpu"
    DEVICE="cpu"
  fi
fi

if [[ "$SKIP_EXTRACT" == "1" ]]; then
  echo "[1/2] skip feature extraction (SKIP_EXTRACT=1)"
else
  echo "[1/2] extracting features..."
  EXTRACT_ARGS=(
    --input "$INPUT_CSV"
    --output-dir "$FEATURE_DIR"
    --id-col "$ID_COL"
    --seq-cols "$SEQ_COLS"
    --mrna-col "$MRNA_COL"
    --align-sirna-col "$ALIGN_SIRNA_COL"
    --align-fallback-col "$ALIGN_FALLBACK_COL"
    --max-mismatch "$MAX_MISMATCH"
    --mrna-window "$MRNA_WINDOW"
    --mrna-model "$MRNA_MODEL"
    --batch-size "$BATCH_SIZE"
    --device "$DEVICE"
  )

  # 本地 mRNA-FM 权重存在则优先复用；不存在则由脚本自动下载。
  if [[ -n "$MRNA_MODEL_PATH" && -f "$MRNA_MODEL_PATH" ]]; then
    EXTRACT_ARGS+=(--mrna-model-path "$MRNA_MODEL_PATH")
  elif [[ -n "$MRNA_MODEL_PATH" ]]; then
    echo "warn: mRNA model not found at $MRNA_MODEL_PATH, fallback to auto-download"
  fi

  "$PYTHON_BIN" "$ROOT/scripts/extract_rnafm_features.py" "${EXTRACT_ARGS[@]}"
fi

echo "[2/2] running final model prediction..."
"$PYTHON_BIN" "$ROOT/scripts/predict_final_model_v2.py" \
  --input-csv "$INPUT_CSV" \
  --feature-dir "$FEATURE_DIR" \
  --model-dir "$MODEL_DIR" \
  --output-csv "$OUTPUT_CSV" \
  --id-col "$ID_COL" \
  --device "$DEVICE" \
  --batch-size "$PRED_BATCH_SIZE" \
  --num-workers "$NUM_WORKERS"

echo "done"
echo "prediction file: $OUTPUT_CSV"
