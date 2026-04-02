# Rebuild OligoFormer No-Mod V2 23only MT1

## 这版模型做了什么

这是在 `v1` 基础上的进一步收敛版，核心变化有 3 个：

- 去掉重复的 `antisense` 分支，只保留更干净的 `sense + guide + target`
- 训练时只使用 `23nt` 的 `antisense`
- 增加 `auc_30` 多任务分类头，同时做回归和二分类

模型同时预测：

- 回归目标：`mRNA_remaining_pct`
- 分类目标：`mRNA_remaining_pct < 30`

## 使用的数据

这版默认仍然只使用原始 open 数据的固定切分：

- 数据目录：
  `/data/design/siRNA/siRNA_score_system_huge/sirna_infer_bundle_20260306_104655/data/splits`

切分不变：

- `train`
- `val`
- `test`

训练时会额外做一个过滤：

- `train` 中只保留 `antisense_len == 23` 的样本

评估时会同时输出：

- 全量 `val/test` 指标
- `23-only val/test` 指标

## 训练方式

直接运行：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v2_23only_mt1
bash run_train.sh
```

推荐双卡运行：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v2_23only_mt1
GPU_LIST=0,1 TRAIN_SEEDS="42 52" RNAFM_BATCH_SIZE=128 TRAIN_BATCH_SIZE=384 NUM_WORKERS=12 EPOCHS=120 PATIENCE=20 bash run_train.sh
```

## 输出位置

默认输出目录：

- `outputs/guide23_mt_dual_seed_v1`

固定快捷入口：

- `outputs/latest`
- `outputs/latest_logs`

常用文件：

- `metrics.json`
- `train_oof_predictions.csv`
- `val_ensemble_predictions.csv`
- `test_ensemble_predictions.csv`

## 备注

- 运行环境为 `torch`
- 这版适合做 `23nt-only` 的对照实验
- 不使用 CM 合并数据
