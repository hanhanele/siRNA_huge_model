# 数据版本总览

当前和训练直接相关的数据版本，一共有 **5 版**。

## 版本 1：原始 open 切分

- 路径：
  [data/splits](/data/design/siRNA/siRNA_score_system_huge/sirna_infer_bundle_20260306_104655/data/splits)
- 来源：
  原始 open 数据集固定 `train/val/test`
- 特点：
  - 不包含 CM 新数据
  - 是最干净的 benchmark 版本
- 对应训练入口：
  - [rebuild_oligoformer_nomod_v1](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v1/README.md)
  - [rebuild_oligoformer_nomod_v2_23only_mt1](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v2_23only_mt1/README.md)
  - [rebuild_oligoformer_nomod_v3_global_context](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/README.md) 的 `run_train.sh`

## 版本 2：open + CM 全量非泄漏版

- 路径：
  [training_splits_holdout_v1](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_holdout_v1/README.md)
- 来源：
  open 主表 + CM 主表合并后生成
- 特点：
  - 保留原始 `val/test`
  - 将不与原始 holdout group 泄漏的 CM 行并入 `train`
  - 数据量最大
- 对应训练入口：
  - [run_train_merged_cm.sh](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_train_merged_cm.sh)

## 版本 3：open + CM 人源肝相关过滤版

- 路径：
  [training_splits_holdout_human_hep_v1](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_holdout_human_hep_v1/README.md)
- 来源：
  open 主表 + CM 主表合并后生成
- 特点：
  - 保留原始 `val/test`
  - 只保留人源、体外、肝相关 CM 样本
  - 当前允许：
    - `Hep3B`
    - `HepG2`
    - `Huh7`
    - `Primary human hepatocytes`
- 对应训练入口：
  - [run_train_merged_cm_human_hep.sh](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_train_merged_cm_human_hep.sh)

## 版本 4：open + CM 全部 human-only 版

- 路径：
  [training_splits_human_all_v1](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_human_all_v1/README.md)
- 来源：
  open 主表 + CM 主表合并后生成
- 特点：
  - open 和 CM 全部一起过滤
  - 只保留 `Homo sapiens`
  - open 原始 `train/val/test` 在过滤后继续保留原始 split 结构
  - CM 中不与过滤后 holdout 泄漏的样本并入 `train`
- 对应训练入口：
  - [run_train_merged_cm_human_all.sh](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_train_merged_cm_human_all.sh)

## 版本 5：open-only human-only 基线版

- 路径：
  [training_splits_open_human_only_v1](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_open_human_only_v1/README.md)
- 来源：
  只使用原始 open 数据
- 特点：
  - 不引入任何 CM 数据
  - 只保留 `Homo sapiens`
  - 保留原始 open 的 split 边界
  - 适合与 “open+CM human-only” 做严格对照
- 对应训练入口：
  - [run_train_open_human_only.sh](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_train_open_human_only.sh)

## 其他相关文件

- 数据合并主目录说明：
  [merge_cm_open_v1/README.md](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/README.md)
- 模型主线说明：
  [rebuild_oligoformer_nomod_v3_global_context/README.md](/data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/README.md)
