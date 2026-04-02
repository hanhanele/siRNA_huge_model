# Rebuild OligoFormer No-Mod V3 Global Context

## 这版模型做了什么

这是当前最完整的一条主线，目标是解决 `v2` 的主要问题：

- 模型在同一个 gene 内部还能排序
- 但跨 gene 的 baseline 校准能力不足

所以这版加入了全局 transcript 信息，核心变化包括：

- 保留 `sense + guide + target_window` 的局部主干
- 保留 `23nt-only` 训练策略
- 保留 `auc_30` 多任务分类头
- 加入整条 `gene_target_seq` 的 pooled `RNA-FM`
- 回归头拆成：
  - `gene baseline head`
  - `guide delta head`
- 按 `gene_target_ncbi_id` 做 group-balanced 训练权重

## 支持的训练数据版本

这版支持 3 种训练数据入口。

### 1. 原始 open 数据

- 数据目录：
  `/data/design/siRNA/siRNA_score_system_huge/sirna_infer_bundle_20260306_104655/data/splits`
- 训练入口：
  [run_train.sh](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_train.sh)

### 2. open + CM 全量非泄漏合并版

- 数据目录：
  `/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_holdout_v1`
- 策略：
  保留原始 `val/test` 不变，只把不与 holdout group 泄漏的 CM 样本并入 `train`
- 训练入口：
  [run_train_merged_cm.sh](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_train_merged_cm.sh)

### 3. open + CM 人源肝相关过滤版

- 数据目录：
  `/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_holdout_human_hep_v1`
- 策略：
  只保留人源、体外、肝相关 CM 样本；当前允许的 `cell_line_donor` 为：
  - `Hep3B`
  - `HepG2`
  - `Huh7`
  - `Primary human hepatocytes`
- 训练入口：
  [run_train_merged_cm_human_hep.sh](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_train_merged_cm_human_hep.sh)

### 4. open + CM 全部 human-only 版

- 数据目录：
  `/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_human_all_v1`
- 策略：
  - open 和 CM 全部一起过滤
  - 只保留 `gene_target_species = Homo sapiens`
  - open 的 `train/val/test` 在过滤后继续保持原始切分结构
  - CM 中不与过滤后 holdout group 泄漏的样本并入 `train`
- 训练入口：
  [run_train_merged_cm_human_all.sh](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_train_merged_cm_human_all.sh)

### 5. open-only human-only 基线版

- 数据目录：
  `/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_open_human_only_v1`
- 策略：
  - 不引入任何 CM 数据
  - 只对原始 open 的 `train/val/test` 做人源过滤
  - 只保留 `gene_target_species = Homo sapiens`
  - 不改变原始 split 边界
- 训练入口：
  [run_train_open_human_only.sh](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_train_open_human_only.sh)

## 如何训练

### 训练原始 open 版

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context
bash run_train.sh
```

### 训练 open + CM 全量非泄漏版

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context
bash run_train_merged_cm.sh
```

### 训练 open + CM 人源肝相关过滤版

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context
bash run_train_merged_cm_human_hep.sh
```

### 训练 open + CM 全部 human-only 版

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context
bash run_train_merged_cm_human_all.sh
```

### 训练 open-only human-only 基线版

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context
bash run_train_open_human_only.sh
```

### 推荐双卡参数

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context
GPU_LIST=0,1 TRAIN_SEEDS="42 52" RNAFM_BATCH_SIZE=128 TRAIN_BATCH_SIZE=384 NUM_WORKERS=12 EPOCHS=120 PATIENCE=20 bash run_train.sh
```

如果是过滤版，把最后的 `bash run_train.sh` 换成：

```bash
bash run_train_merged_cm_human_hep.sh
```

## 中间特征与输出目录

### 原始 open 版

- derived：
  `data/derived_rnafm_globalctx1`
- feature：
  `data/features/rnafm_globalctx1`
- 输出：
  `outputs/global_context_dual_seed_v1`

### open + CM 全量非泄漏版

- derived：
  `data/derived_rnafm_globalctx_cmmerge1`
- feature：
  `data/features/rnafm_globalctx_cmmerge1`
- 输出：
  `outputs/global_context_cmmerge_dual_seed_v1`

### open + CM 人源肝相关过滤版

- derived：
  `data/derived_rnafm_globalctx_cm_humanhep1`
- feature：
  `data/features/rnafm_globalctx_cm_humanhep1`
- 输出：
  `outputs/global_context_cm_humanhep_dual_seed_v1`

### open + CM 全部 human-only 版

- derived：
  `data/derived_rnafm_globalctx_cm_humanall1`
- feature：
  `data/features/rnafm_globalctx_cm_humanall1`
- 输出：
  `outputs/global_context_cm_humanall_dual_seed_v1`

### open-only human-only 基线版

- derived：
  `data/derived_rnafm_open_humanonly1`
- feature：
  `data/features/rnafm_open_humanonly1`
- 输出：
  `outputs/global_context_open_humanonly_dual_seed_v1`

## 常用结果文件

每个 seed 目录下通常会有：

- `metrics.json`
- `train_oof_predictions.csv`
- `val_ensemble_predictions.csv`
- `test_ensemble_predictions.csv`
- `models/fold_*.pkl`

固定快捷入口：

- `outputs/latest`
- `outputs/latest_logs`

## 备注

- 运行环境为 `torch`
- 这是当前最推荐继续迭代的模型主线
- 若只想和旧 benchmark 做最稳定对比，优先试“原始 open 版”或“人源肝相关过滤版”
