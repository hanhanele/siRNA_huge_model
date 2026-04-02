# Rebuild OligoFormer No-Mod V1

## 这版模型做了什么

这是最早的一版无修饰建模分支，主要目标是验证：

- 去掉修饰信息后，模型是否会更稳定
- 使用原始 `antisense` 作为 guide strand 是否更合理
- 使用 `target_window = 3 x len(guide)` 是否更自洽

相对于更早的修饰版，这一版去掉了：

- 修饰对齐 embedding
- 全局修饰 token 编码器
- 修饰计数特征

保留的核心输入包括：

- `siRNA_sense_seq`
- `siRNA_antisense_seq`
- `gene_target_seq`
- 实验条件相关列
- `guide_seq` 和 `target_window` 的 token-level `RNA-FM`

## 使用的数据

这版默认使用原始 open 数据的固定切分：

- 数据目录：
  `/data/design/siRNA/siRNA_score_system_huge/sirna_infer_bundle_20260306_104655/data/splits`
- 对应 split：
  - `train`
  - `val`
  - `test`

这一版不使用 CM 合并数据。

## 训练方式

直接运行：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v1
bash run_train.sh
```

默认会自动完成：

- 生成 `guide_seq / target_window` 中间输入
- 提取 `RNA-FM` 特征
- 双卡并行跑两个 seed

如果你要显式指定双卡参数：

```bash
cd /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v1
GPU_LIST=0,1 TRAIN_SEEDS="42 52" RNAFM_BATCH_SIZE=128 TRAIN_BATCH_SIZE=384 NUM_WORKERS=12 EPOCHS=120 PATIENCE=20 bash run_train.sh
```

## 输出位置

默认输出目录：

- `outputs/nomod_rawguide3x_dual_seed_v1`

常用文件：

- `metrics.json`
- `train_oof_predictions.csv`
- `val_ensemble_predictions.csv`
- `test_ensemble_predictions.csv`

## 备注

- 运行环境为 `torch` conda 环境
- 这版主要是无修饰基线，不是当前最推荐的主线训练入口
