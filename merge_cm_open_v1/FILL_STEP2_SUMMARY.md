# 第 2 步补全总结

本文档记录 `gene_target_seq` 和 `gene_target_species` 的补全过程与最终结果。

## 输入文件

- 第 1 步主合并表：
  [merged_step1_dedup_pending_gene_target_seq.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/merged_step1_dedup_pending_gene_target_seq.csv)
- 待补 accession 清单：
  [missing_gene_target_seq_accessions.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/missing_gene_target_seq_accessions.csv)

## 最终输出

- 主结果表：
  [merged_step2_with_gggenome_gene_target_seq.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/gggenome_fill_v3/merged_step2_with_gggenome_gene_target_seq.csv)
- 审计表：
  [merged_step2_with_gggenome_gene_target_seq.audit.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/gggenome_fill_v3/merged_step2_with_gggenome_gene_target_seq.audit.csv)
- accession 抓取结果表：
  [gggenome_accession_sequences.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/gggenome_fill_v3/gggenome_accession_sequences.csv)
- 未解决 accession 清单：
  [unresolved_accessions_after_gggenome.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/gggenome_fill_v3/unresolved_accessions_after_gggenome.csv)
- 统计摘要：
  [summary_step2.json](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/gggenome_fill_v3/summary_step2.json)

## 最终结果

- 主结果表与 open 原始表头完全一致：
  `same_header = True`
- 主结果表列数：
  `21`
- 总行数：
  `68494`
- `gene_target_seq` 缺失行数：
  `0`
- `gene_target_species` 缺失行数：
  `0`
- `gene_target_ncbi_id` 为空的行数：
  `0`

## 补全策略

本次补全共分 3 层：

### 1. 本地已有信息优先

- 如果同一 accession 已经在第 1 步合并表中出现，且 open 原始数据里已有 `gene_target_seq` 或 `gene_target_species`，则优先直接复用。

### 2. accession 直接检索

- 优先通过 DBCLS GGRNA / GGGenome 体系按 accession 获取 transcript 序列
- 对 DBCLS 未返回或不足的情况，自动使用 NCBI `nuccore fasta` 作为兜底

### 3. 无 accession 的记录做匹配推断

对原始 CM 表中 `Accession_number` 为空的记录，使用以下方法补齐：

- 按 `gene_target_symbol_name` 收集同基因的候选 transcript
- 结合 `cell_line_donor` 提供的物种偏好做候选筛选
- 用该组 siRNA 与各候选 transcript 做局部精确匹配打分
- 选择匹配分数最高且在现有数据中更稳定的 accession 作为填充值

这一步主要解决了原始 CM 表中无 accession 的记录。

## 来源统计

审计表中的来源统计如下：

`gene_target_species_source`

- `ggrna_gbff`: `29050`
- `ncbi_fasta`: `8019`
- `step1_existing`: `1042`
- `ncbi_symbol_species_fallback`: `917`
- `filled_from_gene_symbol_match`: `4032`
- `<NA>`: `25434`

说明：

- `<NA>` 对应原本来自 open 数据集、无需补齐的行
- `filled_from_gene_symbol_match` 对应原始 accession 为空、后续通过“基因名 + siRNA 匹配强度”推断得到的行

## 无 accession 记录的主要推断结果

按 `filled_from_gene_symbol_match` 写回的主要 accession 如下：

- `NM_025225.3`: `1407`
- `NM_005577.4`: `729`
- `XR_001737362.2`: `512`
- `NM_174936`: `309`
- `XM_007999186.2`: `296`
- `NM_001382817.3`: `245`
- `NM_001136230.3`: `176`
- `NM_014495.3`: `166`
- `NR_110451.3`: `126`
- `NM_201414`: `48`
- `NM_016841.4`: `16`
- `XM_005543185.4`: `2`

## 备注

- 主结果表只保留 open 数据集的 21 个标准列，方便后续直接接入原有流程
- 审计表额外保留了：
  - `gene_target_seq_source`
  - `gene_target_species_source`

如果后面还需要，我可以继续做下一步：

- 把这份补全后的表直接替换成新的训练主表
- 再生成一份“只保留高置信度补全样本”的过滤版数据
