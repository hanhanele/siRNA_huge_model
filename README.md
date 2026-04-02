# siRNA Score System Huge

该仓库用于整理 `siRNA_score_system_huge` 目录下的大模型训练、数据整合与推理脚本，重点保留可复用的代码、运行脚本和说明文档。

## 目录说明

- `merge_cm_open_v1/`：开放数据与 CM 数据合并、清洗和拆分脚本。
- `rebuild_oligoformer_nomod_v1/`：第一版 OligoFormer 风格重建训练流程。
- `rebuild_oligoformer_nomod_v2_23only_mt1/`：针对 23 nt 场景的训练流程。
- `rebuild_oligoformer_nomod_v3_global_context/`：带全局上下文特征的训练与推理脚本。
- `sirna_infer_bundle_20260306_104655/`：推理 bundle 中的部署脚本与推理代码。
- `DATA_VERSIONS.md`：数据版本与来源说明。

## Git 收录范围

本仓库默认只提交以下内容：

- Python 脚本
- Shell 脚本
- Markdown 说明文档
- 轻量级配置文件

以下内容默认不纳入 Git：

- 原始数据与中间数据
- `outputs/`、`logs/` 等运行产物
- 模型权重、缓存和特征文件
- 大体积推理 bundle 数据

## 使用说明

1. 在各子目录阅读对应 `README.md`。
2. 根据需要准备本地数据、模型权重与运行环境。
3. 运行各目录中的 `run_*.sh` 或 Python 脚本完成训练、特征抽取或推理。

## 备注

如果后续需要共享可复现实验，建议优先补充：

- 环境依赖文件
- 数据准备步骤
- 最小可运行示例
