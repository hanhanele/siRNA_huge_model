#!/usr/bin/env bash
set -euo pipefail

# 说明：使用确认实验中按验证集更优的 confirm_b 超参进行完整训练。
# 可通过环境变量覆盖任意参数，例如：
#   OUTPUT_DIR=/home/ubuntu/siRNA_score_model/outputs/final_confirm_b_v2 bash scripts/run_final_confirm_b.sh

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LR="${LR:-7e-4}"
D_MODEL="${D_MODEL:-256}"
N_LAYERS="${N_LAYERS:-3}"
DROPOUT="${DROPOUT:-0.10}"
THERMO_HIDDEN="${THERMO_HIDDEN:-128}"
MIXUP_ALPHA="${MIXUP_ALPHA:-0.0}"
K_FOLDS="${K_FOLDS:-5}"
REPEATS="${REPEATS:-2}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-14}"
SELECTION_METRIC="${SELECTION_METRIC:-spearman}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/final_confirm_b}"
EXP_TAG="${EXP_TAG:-final_confirm_b}"

LR="$LR" \
D_MODEL="$D_MODEL" \
N_LAYERS="$N_LAYERS" \
DROPOUT="$DROPOUT" \
THERMO_HIDDEN="$THERMO_HIDDEN" \
MIXUP_ALPHA="$MIXUP_ALPHA" \
K_FOLDS="$K_FOLDS" \
REPEATS="$REPEATS" \
EPOCHS="$EPOCHS" \
PATIENCE="$PATIENCE" \
SELECTION_METRIC="$SELECTION_METRIC" \
OUTPUT_DIR="$OUTPUT_DIR" \
EXP_TAG="$EXP_TAG" \
bash "$ROOT/work.sh"
