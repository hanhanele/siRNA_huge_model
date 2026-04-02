#!/usr/bin/env bash
# 超参数网格搜索脚本
# 用法: nohup bash scripts/hyperparam_search.sh > search.log 2>&1 &
#
# 搜索完成后查看结果:
#   cat outputs/experiments.csv
#   或查看脚本末尾自动输出的 Top-10 排名
#
# 自定义搜索空间: 直接编辑下方数组
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/ENTER/envs/model/bin/python}"

# ====== 搜索空间（按需编辑）======
# 已根据历史结果收敛到“高学习率 + 低 dropout + 关闭 mixup + 增容量”方向
LR_LIST="${LR_LIST:-5e-4 7e-4}"
D_MODEL_LIST="${D_MODEL_LIST:-256 320}"
N_LAYERS_LIST="${N_LAYERS_LIST:-3 4}"
DROPOUT_LIST="${DROPOUT_LIST:-0.10 0.15 0.20}"
THERMO_HIDDEN_LIST="${THERMO_HIDDEN_LIST:-128 192}"
MIXUP_LIST="${MIXUP_LIST:-0.0}"
# ====== 固定参数 ======
SEARCH_K_FOLDS="${SEARCH_K_FOLDS:-5}"
SEARCH_REPEATS="${SEARCH_REPEATS:-1}"
SEARCH_EPOCHS="${SEARCH_EPOCHS:-80}"
SEARCH_PATIENCE="${SEARCH_PATIENCE:-12}"
SEARCH_BATCH_SIZE="${SEARCH_BATCH_SIZE:-256}"
SEARCH_SELECTION_METRIC="${SEARCH_SELECTION_METRIC:-spearman}"

total=0
for _ in $LR_LIST; do for _ in $D_MODEL_LIST; do for _ in $N_LAYERS_LIST; do for _ in $DROPOUT_LIST; do for _ in $THERMO_HIDDEN_LIST; do for _ in $MIXUP_LIST; do total=$((total+1)); done; done; done; done; done; done

echo "========================================"
echo "  Hyperparameter Search"
echo "  Configurations: $total"
echo "  K_FOLDS=$SEARCH_K_FOLDS  REPEATS=$SEARCH_REPEATS  EPOCHS=$SEARCH_EPOCHS"
echo "  SELECTION_METRIC=$SEARCH_SELECTION_METRIC"
echo "  Start: $(date '+%F %T')"
echo "========================================"

count=0
failed=0
for lr in $LR_LIST; do
  for dm in $D_MODEL_LIST; do
    for nl in $N_LAYERS_LIST; do
      for dr in $DROPOUT_LIST; do
        for th in $THERMO_HIDDEN_LIST; do
          for mx in $MIXUP_LIST; do
            count=$((count + 1))
            tag="s_lr${lr}_d${dm}_L${nl}_do${dr}_th${th}_mx${mx}"
            out="$ROOT/outputs/search/${tag}"

            echo ""
            echo ">>> [$count/$total] $tag  $(date '+%T')"

            if [[ -f "$out/metrics.json" ]]; then
              echo "    [skip] already done"
              continue
            fi

            LR="$lr" \
            D_MODEL="$dm" \
            N_LAYERS="$nl" \
            DROPOUT="$dr" \
            THERMO_HIDDEN="$th" \
            MIXUP_ALPHA="$mx" \
            SELECTION_METRIC="$SEARCH_SELECTION_METRIC" \
            BATCH_SIZE="$SEARCH_BATCH_SIZE" \
            K_FOLDS="$SEARCH_K_FOLDS" \
            REPEATS="$SEARCH_REPEATS" \
            EPOCHS="$SEARCH_EPOCHS" \
            PATIENCE="$SEARCH_PATIENCE" \
            OUTPUT_DIR="$out" \
            EXP_TAG="$tag" \
            bash "$ROOT/work.sh" || { echo "    [FAIL] $tag"; failed=$((failed+1)); }
          done
        done
      done
    done
  done
done

echo ""
echo "========================================"
echo "  Search Complete: $count/$total run, $failed failed"
echo "  End: $(date '+%F %T')"
echo "========================================"

# 自动输出 Top-10 排名
EXP_CSV="$ROOT/outputs/search/experiments.csv"
if [[ ! -f "$EXP_CSV" && -f "$ROOT/outputs/experiments.csv" ]]; then
  EXP_CSV="$ROOT/outputs/experiments.csv"
fi
if [[ -f "$EXP_CSV" ]]; then
  echo ""
  "$PYTHON_BIN" -c "
import csv
from pathlib import Path
import pandas as pd

def load_experiment_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        # 兼容历史列演进造成的“同一文件不同行字段数不一致”。
        with path.open('r', encoding='utf-8', newline='') as f:
            rows = list(csv.reader(f))
        if not rows:
            return pd.DataFrame()
        header = rows[0]
        data_rows = rows[1:]
        max_len = max((len(r) for r in data_rows), default=len(header))
        if len(header) < max_len:
            header = header + [f'extra_col_{i+1}' for i in range(max_len - len(header))]
        aligned = []
        for r in data_rows:
            if len(r) < len(header):
                r = r + [''] * (len(header) - len(r))
            elif len(r) > len(header):
                r = r[:len(header)]
            aligned.append(r)
        return pd.DataFrame(aligned, columns=header)

df = load_experiment_csv(Path('$EXP_CSV'))
search = df[df['exp_tag'].str.startswith('s_', na=False)].copy()
if search.empty:
    print('No search results found')
    exit(0)
search['val_spearman'] = pd.to_numeric(search['val_spearman'], errors='coerce')
search = search.dropna(subset=['val_spearman'])
if search.empty:
    print('No valid val_spearman rows found')
    exit(0)
search = search.sort_values('val_spearman', ascending=False).reset_index(drop=True)
search.index += 1
search.index.name = 'rank'
show_cols = [
    'exp_tag',
    'val_rmse','val_r2','val_spearman','val_auc_30','val_prec_at_10pct',
    'test_rmse','test_r2','test_spearman','test_auc_30','test_prec_at_10pct',
]
show_cols = [c for c in show_cols if c in search.columns]
print('=== Top 10 by val_spearman ===')
print(search[show_cols].head(10).to_string())
best = search.iloc[0]
print()
print(f'BEST: {best[\"exp_tag\"]}')
for s in ['val', 'test']:
    parts = []
    for m in ['rmse','r2','spearman','auc_30','prec_at_10pct']:
        k = f'{s}_{m}'
        if k in best and str(best[k]):
            parts.append(f'{m}={best[k]}')
    print(f'  {s}: {\"  \".join(parts)}')
"
fi
