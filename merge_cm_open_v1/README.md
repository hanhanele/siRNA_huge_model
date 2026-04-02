# Merge CM + Open V1

## 目录用途

这个目录负责把两份原始数据整理成可训练的数据版本：

- [CMsiRNA_data_update.tsv](/data/design/siRNA/siRNA_score_system_huge/data/CMsiRNA_data_update.tsv)
- [siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.csv](/data/design/siRNA/siRNA_score_system_huge/data/siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.csv)

这里不直接训练模型，主要负责：

- 字段对齐
- overlap 去重
- 补齐 `gene_target_seq`
- 补齐 `gene_target_species`
- 生成后续训练所需的 split 数据版本

## 当前主要数据产物

### 1. 第 1 步主合并表

- [merged_step1_dedup_pending_gene_target_seq.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/merged_step1_dedup_pending_gene_target_seq.csv)

作用：

- 按 open 数据集的 21 列标准表头输出
- 做完严格 overlap 去重
- 但 `gene_target_seq` 还未完全补齐

### 2. 第 2 步完整补齐主表

- [merged_step2_with_gggenome_gene_target_seq.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/gggenome_fill_v3/merged_step2_with_gggenome_gene_target_seq.csv)

作用：

- `gene_target_seq` 已补齐
- `gene_target_species` 已补齐
- 可以作为后续训练 split 的统一输入主表

### 3. 训练数据版本 A：open + CM 全量非泄漏版

- [training_splits_holdout_v1](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_holdout_v1)

策略：

- 保留原始 open 的 `val/test`
- 把不和 holdout group 泄漏的 CM 样本并入 `train`

### 4. 训练数据版本 B：open + CM 人源肝相关过滤版

- [training_splits_holdout_human_hep_v1](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_holdout_human_hep_v1)

策略：

- 保留原始 open 的 `val/test`
- 只保留人源、体外、肝相关 CM 样本并入 `train`

### 5. 训练数据版本 C：open + CM 全部 human-only 版

- [training_splits_human_all_v1](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_human_all_v1/README.md)

策略：

- open 和 CM 全部一起过滤
- 只保留 `Homo sapiens`
- CM 中不与 holdout 泄漏的样本并入 `train`

### 6. 训练数据版本 D：open-only human-only 基线版

- [training_splits_open_human_only_v1](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_open_human_only_v1/README.md)

策略：

- 不引入任何 CM 数据
- 只对原始 open 的 `train/val/test` 做 `Homo sapiens` 过滤
- 保留原始 split 边界

## 主要脚本

### 第 1 步：构建基础合并表

- [build_step1_merge.py](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/build_step1_merge.py)

运行：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1
conda run --no-capture-output -n torch python build_step1_merge.py
```

### 第 2 步：补齐 `gene_target_seq` 和 `gene_target_species`

- [fill_gene_target_seq_from_gggenome.py](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/fill_gene_target_seq_from_gggenome.py)

运行：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1
conda run --no-capture-output -n torch python fill_gene_target_seq_from_gggenome.py
```

### 第 3 步：从完整主表生成训练 split

- [build_training_splits_from_merged.py](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/build_training_splits_from_merged.py)

生成全量非泄漏版：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1
conda run --no-capture-output -n torch python build_training_splits_from_merged.py
```

生成人源肝相关过滤版：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1
conda run --no-capture-output -n torch python build_training_splits_from_merged.py \
  --output-dir /data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_holdout_human_hep_v1 \
  --cm-filter-profile human_invitro_hepatocyte
```

生成 open + CM 全部 human-only 版：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1
conda run --no-capture-output -n torch python build_training_splits_from_merged.py \
  --output-dir /data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_human_all_v1 \
  --global-filter-profile human_all \
  --cm-filter-profile all_nonleaking
```

生成 open-only human-only 基线版：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1
conda run --no-capture-output -n torch python build_open_filtered_splits.py \
  --output-dir /data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_open_human_only_v1 \
  --global-filter-profile human_all
```

## 中文说明文件

如果你要回查详细过程，可以看这些中文说明：

- [MERGE_SUMMARY.md](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/MERGE_SUMMARY.md)
- [FILL_STEP2_SUMMARY.md](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/FILL_STEP2_SUMMARY.md)
