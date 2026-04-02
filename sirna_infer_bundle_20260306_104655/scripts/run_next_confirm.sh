#!/usr/bin/env bash
set -euo pipefail

# 目的：
# 1) 对两组候选超参做多 seed 确认性复训；
# 2) 自动汇总 outputs/confirm/experiments.csv，给出均值/标准差。

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK_SH="$ROOT/work.sh"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/ENTER/envs/model/bin/python}"

if [[ ! -x "$WORK_SH" ]]; then
  echo "未找到可执行脚本: $WORK_SH"
  exit 1
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "python 不可执行: $PYTHON_BIN"
  exit 1
fi

# 可按需覆盖：
#   SEEDS="42 52 62" bash scripts/run_next_confirm.sh
#   DEVICE=cuda BATCH_SIZE=256 bash scripts/run_next_confirm.sh
SEEDS="${SEEDS:-42 52 62}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-14}"
NUM_WORKERS="${NUM_WORKERS:-4}"
USE_AMP="${USE_AMP:-1}"

# 每个 seed 只跑 1 次，避免把“重复 KFold”和“多 seed”叠加导致训练量过大。
REPEATS="${REPEATS:-1}"

CONFIRM_ROOT="$ROOT/outputs/confirm"
LOG_DIR="$CONFIRM_ROOT/logs"
mkdir -p "$LOG_DIR"

echo "开始确认性复训: $(date '+%F %T')"
echo "SEEDS=$SEEDS"
echo "输出目录: $CONFIRM_ROOT"

run_case() {
  local case_name="$1"
  local lr="$2"
  local d_model="$3"
  local n_layers="$4"
  local dropout="$5"
  local thermo_hidden="$6"
  local mixup_alpha="$7"
  local seed="$8"

  local tag="${case_name}_s${seed}"
  local out_dir="$CONFIRM_ROOT/$tag"
  local log_file="$LOG_DIR/${tag}.log"

  echo ""
  echo ">>> 运行 $tag"
  echo "    lr=$lr d_model=$d_model n_layers=$n_layers dropout=$dropout thermo_hidden=$thermo_hidden mixup_alpha=$mixup_alpha seed=$seed"

  (
    cd "$ROOT"
    LR="$lr" \
    D_MODEL="$d_model" \
    N_LAYERS="$n_layers" \
    DROPOUT="$dropout" \
    THERMO_HIDDEN="$thermo_hidden" \
    MIXUP_ALPHA="$mixup_alpha" \
    SEED="$seed" \
    REPEATS="$REPEATS" \
    DEVICE="$DEVICE" \
    BATCH_SIZE="$BATCH_SIZE" \
    EPOCHS="$EPOCHS" \
    PATIENCE="$PATIENCE" \
    NUM_WORKERS="$NUM_WORKERS" \
    USE_AMP="$USE_AMP" \
    OUTPUT_DIR="$out_dir" \
    EXP_TAG="$tag" \
    bash "$WORK_SH"
  ) 2>&1 | tee "$log_file"
}

for seed in $SEEDS; do
  # 候选 A: 按 val_spearman 最优
  run_case "confirm_a" "5e-4" "256" "3" "0.10" "128" "0.0" "$seed"
  # 候选 B: 按 test_spearman 更优
  run_case "confirm_b" "7e-4" "256" "3" "0.10" "128" "0.0" "$seed"
done

echo ""
echo "开始汇总: $(date '+%F %T')"

"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import pandas as pd

csv_path = Path("outputs/confirm/experiments.csv")
if not csv_path.exists():
    raise SystemExit(f"未找到汇总文件: {csv_path}")

df = pd.read_csv(csv_path)
if "exp_tag" not in df.columns:
    raise SystemExit("experiments.csv 缺少 exp_tag 列")

mask = df["exp_tag"].astype(str).str.startswith(("confirm_a_s", "confirm_b_s"), na=False)
sub = df[mask].copy()
if sub.empty:
    raise SystemExit("未找到 confirm_a/confirm_b 结果")

for c in ["val_spearman", "test_spearman", "val_rmse", "test_rmse", "val_auc_30", "test_auc_30"]:
    if c in sub.columns:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")

sub["case"] = sub["exp_tag"].str.extract(r"^(confirm_[ab])_s\d+$", expand=False)
metric_cols = [c for c in ["val_spearman", "test_spearman", "val_rmse", "test_rmse", "val_auc_30", "test_auc_30"] if c in sub.columns]

agg = sub.groupby("case", dropna=True)[metric_cols].agg(["mean", "std"]).round(4)
print("=== confirm 实验汇总（均值/标准差）===")
print(agg.to_string())

rank_col = "val_spearman" if "val_spearman" in metric_cols else metric_cols[0]
best_case = agg[(rank_col, "mean")].idxmax()
print()
print(f"建议优先方案: {best_case}（按 {rank_col} 均值最高）")

print()
print("=== 明细结果 ===")
show_cols = [c for c in ["exp_tag", "val_spearman", "test_spearman", "val_rmse", "test_rmse", "val_auc_30", "test_auc_30"] if c in sub.columns]
print(sub.sort_values(["case", "exp_tag"])[show_cols].to_string(index=False))
PY

echo ""
echo "全部完成: $(date '+%F %T')"
echo "日志目录: $LOG_DIR"
echo "汇总文件: $CONFIRM_ROOT/experiments.csv"
