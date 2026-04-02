#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CONDA_ENV="${CONDA_ENV:-torch}"

DATA_DIR="${DATA_DIR:-$ROOT/../sirna_infer_bundle_20260306_104655/data/splits}"
DERIVED_DIR="${DERIVED_DIR:-$ROOT/data/derived_rnafm_globalctx1}"
FEATURE_DIR="${FEATURE_DIR:-$ROOT/data/features/rnafm_globalctx1}"
RUN_ROOT="${RUN_ROOT:-$ROOT/outputs/global_context_dual_seed_v1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"

RNAFM_ROOT="${RNAFM_ROOT:-/data/design/siRNA/OligoFormer/RNA-FM}"
MODEL_PATH="${MODEL_PATH:-/data/design/siRNA/OligoFormer/RNA-FM/redevelop/pretrained/RNA-FM_pretrained.pth}"

GPU_LIST="${GPU_LIST:-0,1}"
TRAIN_SEEDS="${TRAIN_SEEDS:-42 52}"
DEVICE="${DEVICE:-cuda}"

RNAFM_BATCH_SIZE="${RNAFM_BATCH_SIZE:-128}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-384}"
NUM_WORKERS="${NUM_WORKERS:-12}"
EPOCHS="${EPOCHS:-120}"
PATIENCE="${PATIENCE:-20}"
FOLDS="${FOLDS:-5}"
USE_AMP="${USE_AMP:-1}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
GUIDE_LEN="${GUIDE_LEN:-24}"
WINDOW_FLANK="${WINDOW_FLANK:-0}"
TARGET_LEN="${TARGET_LEN:-72}"
TRAIN_ANTI_LEN="${TRAIN_ANTI_LEN:-23}"
EVAL_ANTI_LEN="${EVAL_ANTI_LEN:-23}"
CLS_THRESHOLD="${CLS_THRESHOLD:-30}"
CLS_LOSS_WEIGHT="${CLS_LOSS_WEIGHT:-0.35}"
CLS_SCORE_WEIGHT="${CLS_SCORE_WEIGHT:-0.15}"
BASELINE_LOSS_WEIGHT="${BASELINE_LOSS_WEIGHT:-0.30}"
DELTA_LOSS_WEIGHT="${DELTA_LOSS_WEIGHT:-0.20}"
GROUP_BALANCE_POWER="${GROUP_BALANCE_POWER:-0.50}"

EXTRA_ARGS=("$@")

mkdir -p "$DERIVED_DIR" "$FEATURE_DIR" "$RUN_ROOT" "$LOG_DIR"
ln -sfn "$RUN_ROOT" "$ROOT/outputs/latest"
ln -sfn "$LOG_DIR" "$ROOT/outputs/latest_logs"
printf '%s\n' "$RUN_ROOT" > "$ROOT/outputs/LATEST_RUN.txt"
printf '%s\n' "$LOG_DIR" > "$ROOT/outputs/LATEST_LOG_DIR.txt"

IFS=',' read -r -a GPUS <<<"$GPU_LIST"
read -r -a SEEDS <<<"$TRAIN_SEEDS"

if (( ${#GPUS[@]} == 0 )); then
  echo "[error] GPU_LIST is empty"
  exit 1
fi

if (( ${#SEEDS[@]} == 0 )); then
  echo "[error] TRAIN_SEEDS is empty"
  exit 1
fi

if (( ${#SEEDS[@]} > ${#GPUS[@]} )); then
  echo "[error] direct formal mode expects seed count <= gpu count"
  echo "        GPU_LIST=$GPU_LIST"
  echo "        TRAIN_SEEDS=$TRAIN_SEEDS"
  exit 1
fi

echo "== Formal Guide-Target Global-Context Training =="
echo "ROOT=$ROOT"
echo "DATA_DIR=$DATA_DIR"
echo "DERIVED_DIR=$DERIVED_DIR"
echo "FEATURE_DIR=$FEATURE_DIR"
echo "RUN_ROOT=$RUN_ROOT"
echo "GPU_LIST=$GPU_LIST"
echo "TRAIN_SEEDS=$TRAIN_SEEDS"
echo "RNAFM_BATCH_SIZE=$RNAFM_BATCH_SIZE"
echo "TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE"
echo "NUM_WORKERS=$NUM_WORKERS"
echo "EPOCHS=$EPOCHS"
echo "PATIENCE=$PATIENCE"
echo "GUIDE_LEN=$GUIDE_LEN"
echo "WINDOW_FLANK=$WINDOW_FLANK"
echo "TARGET_LEN=$TARGET_LEN"
echo "TRAIN_ANTI_LEN=$TRAIN_ANTI_LEN"
echo "EVAL_ANTI_LEN=$EVAL_ANTI_LEN"
echo "CLS_THRESHOLD=$CLS_THRESHOLD"
echo "BASELINE_LOSS_WEIGHT=$BASELINE_LOSS_WEIGHT"
echo "DELTA_LOSS_WEIGHT=$DELTA_LOSS_WEIGHT"
echo "GROUP_BALANCE_POWER=$GROUP_BALANCE_POWER"
echo

echo "== Step 1/3: Prepare Derived RNA-FM Inputs =="
conda run --no-capture-output -n "$CONDA_ENV" python "$ROOT/scripts/prepare_rnafm_inputs.py" \
  --data-dir "$DATA_DIR" \
  --output-dir "$DERIVED_DIR" \
  --guide-len "$GUIDE_LEN" \
  --window-flank "$WINDOW_FLANK"

feature_matches_input() {
  local input_csv="$1"
  local guide_npz="$2"
  local target_npz="$3"
  local transcript_npz="$4"
  local status
  status="$(INPUT_CSV="$input_csv" GUIDE_NPZ="$guide_npz" TARGET_NPZ="$target_npz" TRANSCRIPT_NPZ="$transcript_npz" \
    conda run --no-capture-output -n "$CONDA_ENV" python - <<'PY'
import os
from pathlib import Path

import numpy as np
import pandas as pd

input_csv = Path(os.environ["INPUT_CSV"])
guide_npz = Path(os.environ["GUIDE_NPZ"])
target_npz = Path(os.environ["TARGET_NPZ"])
transcript_npz = Path(os.environ["TRANSCRIPT_NPZ"])
ids_ref = pd.read_csv(input_csv, usecols=["id"])["id"].to_numpy()

def matches(path: Path) -> bool:
    if not path.exists():
        return False
    with np.load(path, allow_pickle=True) as data:
        ids = data["ids"]
        if ids.dtype == object:
            ids = ids.astype(str)
    if ids_ref.dtype == object:
        ref = ids_ref.astype(str)
    else:
        ref = ids_ref
    return len(ids) == len(ref) and np.array_equal(ids, ref)

ok = matches(guide_npz) and matches(target_npz) and matches(transcript_npz)
print("1" if ok else "0")
PY
  )"
  [[ "$status" == "1" ]]
}

extract_split() {
  local split="$1"
  local gpu="$2"
  local input_csv="$DERIVED_DIR/siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.${split}.oligoformer_inputs.csv"
  local guide_npz="$FEATURE_DIR/siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.${split}.oligoformer_inputs.guide_seq.rnafm_token128.npz"
  local target_npz="$FEATURE_DIR/siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.${split}.oligoformer_inputs.target_window.rnafm_token128.npz"
  local transcript_npz="$FEATURE_DIR/siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.${split}.oligoformer_inputs.transcript_seq.rnafm_transcript_pooled.npz"
  local log_file="$LOG_DIR/rnafm_${split}.log"
  local transcript_log_file="$LOG_DIR/rnafm_${split}_transcript.log"

  if [[ "$FORCE_PREPARE" != "1" ]] && feature_matches_input "$input_csv" "$guide_npz" "$target_npz" "$transcript_npz"; then
    echo "[skip] RNA-FM features already exist for split=$split"
    return 0
  fi

  echo "[run ] RNA-FM extraction split=$split gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" \
  conda run --no-capture-output -n "$CONDA_ENV" python "$ROOT/scripts/extract_rnafm_token128.py" \
    --input "$input_csv" \
    --output-dir "$FEATURE_DIR" \
    --seq-cols "guide_seq,target_window" \
    --id-col id \
    --device "$DEVICE" \
    --batch-size "$RNAFM_BATCH_SIZE" \
    --rnafm-root "$RNAFM_ROOT" \
    --model-path "$MODEL_PATH" \
    >"$log_file" 2>&1

  echo "[run ] transcript RNA-FM extraction split=$split gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" \
  conda run --no-capture-output -n "$CONDA_ENV" python "$ROOT/scripts/extract_rnafm_transcript_pooled.py" \
    --input "$input_csv" \
    --output-dir "$FEATURE_DIR" \
    --seq-col transcript_seq \
    --id-col id \
    --device "$DEVICE" \
    --batch-size 16 \
    --rnafm-root "$RNAFM_ROOT" \
    --model-path "$MODEL_PATH" \
    >"$transcript_log_file" 2>&1
}

echo
echo "== Step 2/3: Extract RNA-FM Features =="

extract_train_pid=""
extract_aux_pid=""

if (( ${#GPUS[@]} >= 2 )); then
  (
    extract_split train "${GPUS[0]}"
  ) &
  extract_train_pid=$!
  (
    extract_split val "${GPUS[1]}"
    extract_split test "${GPUS[1]}"
  ) &
  extract_aux_pid=$!
else
  extract_split train "${GPUS[0]}"
  extract_split val "${GPUS[0]}"
  extract_split test "${GPUS[0]}"
fi

if [[ -n "$extract_train_pid" ]]; then
  wait "$extract_train_pid"
fi
if [[ -n "$extract_aux_pid" ]]; then
  wait "$extract_aux_pid"
fi

train_seed() {
  local seed="$1"
  local gpu="$2"
  local out_dir="$RUN_ROOT/seed${seed}"
  local log_file="$LOG_DIR/train_seed${seed}.log"

  mkdir -p "$out_dir"
  echo "[run ] training seed=$seed gpu=$gpu out=$out_dir"
  CUDA_VISIBLE_DEVICES="$gpu" \
  conda run --no-capture-output -n "$CONDA_ENV" python "$ROOT/scripts/train_oligoformer_nomod_regressor_v1.py" \
    --data-dir "$DATA_DIR" \
    --feature-dir "$FEATURE_DIR" \
    --output-dir "$out_dir" \
    --device "$DEVICE" \
    --epochs "$EPOCHS" \
    --batch-size "$TRAIN_BATCH_SIZE" \
    --patience "$PATIENCE" \
    --num-workers "$NUM_WORKERS" \
    --seed "$seed" \
    --folds "$FOLDS" \
    --guide-len "$GUIDE_LEN" \
    --target-len "$TARGET_LEN" \
    --window-flank "$WINDOW_FLANK" \
    --train-antisense-len "$TRAIN_ANTI_LEN" \
    --eval-antisense-len "$EVAL_ANTI_LEN" \
    --cls-threshold "$CLS_THRESHOLD" \
    --cls-loss-weight "$CLS_LOSS_WEIGHT" \
    --cls-score-weight "$CLS_SCORE_WEIGHT" \
    --baseline-loss-weight "$BASELINE_LOSS_WEIGHT" \
    --delta-loss-weight "$DELTA_LOSS_WEIGHT" \
    --group-balance-power "$GROUP_BALANCE_POWER" \
    $( [[ "$USE_AMP" == "1" ]] && printf '%s' '--use-amp' ) \
    "${EXTRA_ARGS[@]}" \
    >"$log_file" 2>&1
}

echo
echo "== Step 3/3: Formal Training =="

train_pids=()
for idx in "${!SEEDS[@]}"; do
  seed="${SEEDS[$idx]}"
  gpu="${GPUS[$idx]}"
  (
    train_seed "$seed" "$gpu"
  ) &
  train_pids+=("$!")
done

for pid in "${train_pids[@]}"; do
  wait "$pid"
done

echo
echo "== Finished =="
echo "Logs: $LOG_DIR"
echo "Outputs: $RUN_ROOT"
echo

RUN_ROOT_ENV="$RUN_ROOT" CONDA_ENV_ENV="$CONDA_ENV" conda run --no-capture-output -n "$CONDA_ENV" python - <<'PY'
import json
import os
from pathlib import Path

run_root = Path(os.environ["RUN_ROOT_ENV"])
rows = []
for seed_dir in sorted(run_root.glob("seed*")):
    metrics_path = seed_dir / "metrics.json"
    if not metrics_path.exists():
        continue
    payload = json.loads(metrics_path.read_text())
    row = {
        "seed": seed_dir.name,
        "oof_spearman": payload["metrics"]["oof"]["spearman"],
        "val_spearman": payload["metrics"]["val"]["spearman"],
        "test_spearman": payload["metrics"]["test"]["spearman"],
        "oof_auc_30_cls": payload["metrics"]["oof"]["auc_30_cls"],
        "val_auc_30_cls": payload["metrics"]["val"]["auc_30_cls"],
        "test_auc_30_cls": payload["metrics"]["test"]["auc_30_cls"],
        "val23_spearman": payload["metrics"]["val_23only"]["spearman"],
        "test23_spearman": payload["metrics"]["test_23only"]["spearman"],
        "val23_auc_30_cls": payload["metrics"]["val_23only"]["auc_30_cls"],
        "test23_auc_30_cls": payload["metrics"]["test_23only"]["auc_30_cls"],
        "val_rmse": payload["metrics"]["val"]["rmse"],
        "test_rmse": payload["metrics"]["test"]["rmse"],
    }
    rows.append(row)

if not rows:
    print("No metrics.json found under", run_root)
    raise SystemExit(0)

print("Summary:")
for row in rows:
    print(
        row["seed"],
        json.dumps(
            {
                "oof_spearman": round(row["oof_spearman"], 4),
                "val_spearman": round(row["val_spearman"], 4),
                "test_spearman": round(row["test_spearman"], 4),
                "oof_auc_30_cls": round(row["oof_auc_30_cls"], 4),
                "val_auc_30_cls": round(row["val_auc_30_cls"], 4),
                "test_auc_30_cls": round(row["test_auc_30_cls"], 4),
                "val23_spearman": round(row["val23_spearman"], 4),
                "test23_spearman": round(row["test23_spearman"], 4),
                "val23_auc_30_cls": round(row["val23_auc_30_cls"], 4),
                "test23_auc_30_cls": round(row["test23_auc_30_cls"], 4),
                "val_rmse": round(row["val_rmse"], 4),
                "test_rmse": round(row["test_rmse"], 4),
            }
        ),
    )

best = max(rows, key=lambda x: x["val_spearman"])
print()
print("Best by val_spearman:", best["seed"])
PY
