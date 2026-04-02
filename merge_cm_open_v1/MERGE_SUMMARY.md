# 合并总结

本文档用于说明以下两个来源表格是如何对齐并合并的：

- 来源 1：[CMsiRNA_data_update.tsv](/data/design/siRNA/siRNA_score_system_huge/data/CMsiRNA_data_update.tsv)
- 来源 2：[siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.csv](/data/design/siRNA/siRNA_score_system_huge/data/siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.csv)

当前主合并表为：

- [merged_step1_dedup_pending_gene_target_seq.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/merged_step1_dedup_pending_gene_target_seq.csv)

主合并表被刻意限制为与 open 数据集完全相同的 21 个表头，且列顺序一致。

## 当前产物

- 主合并表：
  [merged_step1_dedup_pending_gene_target_seq.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/merged_step1_dedup_pending_gene_target_seq.csv)
- 审计表，包含来源与 overlap 辅助信息：
  [merged_step1_dedup_pending_gene_target_seq.audit.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/merged_step1_dedup_pending_gene_target_seq.audit.csv)
- 第 1 步统计摘要：
  [summary_step1.json](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/summary_step1.json)
- 从 CM 中移除的严格重叠记录：
  [strict_overlap_removed_cm_rows.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/strict_overlap_removed_cm_rows.csv)
- 被保留的软重叠 key：
  [soft_overlap_acc_duplex_keys.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/soft_overlap_acc_duplex_keys.csv)
- 仍缺少 `gene_target_seq` 的 accession：
  [missing_gene_target_seq_accessions.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/missing_gene_target_seq_accessions.csv)

## 字段映射关系

### 从 CM 映射到 open 表头的直接或近似直接对应列

`id`

- open：`id`
- CM：`ID`
- 合并规则：CM 记录统一写成 `cm::<ID>`，避免与 open 的原始 `id` 冲突

`publication_id`

- open：`publication_id`
- CM：`patent_ID`

`gene_target_symbol_name`

- open：`gene_target_symbol_name`
- CM：`Target_Gene`

`gene_target_ncbi_id`

- open：`gene_target_ncbi_id`
- CM：`Accession_number`

`siRNA_duplex_id`

- open：`siRNA_duplex_id`
- CM：`The_name_of_double_helix`

`siRNA_sense_seq`

- open：`siRNA_sense_seq`
- CM：`Sense_seqence`
- 合并规则：统一转成 RNA 字母表，`T -> U`

`siRNA_antisense_seq`

- open：`siRNA_antisense_seq`
- CM：`Antisense_seqence`
- 合并规则：统一转成 RNA 字母表，`T -> U`

`cell_line_donor`

- open：`cell_line_donor`
- CM：`Cell_Type`

`siRNA_concentration`

- open：`siRNA_concentration`
- CM：从 `Concentration` 中解析数值部分

`concentration_unit`

- open：`concentration_unit`
- CM：从 `Concentration` 中解析单位部分

`Duration_after_transfection_h`

- open：`Duration_after_transfection_h`
- CM：从 `Time_of_administration` 中解析小时数

`modified_siRNA_sense_seq`

- open：`modified_siRNA_sense_seq`
- CM：`Modifications_sense_strand`

`modified_siRNA_antisense_seq`

- open：`modified_siRNA_antisense_seq`
- CM：`Modifications_AntiSense_strand`

`mRNA_remaining_pct`

- open：`mRNA_remaining_pct`
- CM：`100 - Inhibition`
- 校验结论：在严格重叠记录上，该关系与 open 表完全一致

`print_error_flag`

- open：`print_error_flag`
- CM：当前统一填 `0`

### 从 open 表中部分补齐的字段

`gene_target_seq`

- open：直接保留原值
- CM：如果相同 accession 已经出现在 open 中，则直接从 open 补齐
- 其他情况：当前主表中先留空，并记录为待后续补齐

## open 表头中，目前对 CM 仍为空或仅部分可用的字段

`gene_target_species`

- open 中有该字段
- CM 当前没有可直接一一对应的列
- 当前状态：CM 行为空
- 后续可能来源：根据 accession 推断，或从后续序列检索数据库中补充

`animal_model`

- open 中有该字段
- CM 当前没有可直接对应的字段
- 当前状态：CM 行为空

`Transfection_method`

- open 中有该字段
- CM 当前没有可直接对应的字段
- 当前状态：CM 行为空

`modified_siRNA_sense_seq_list`

- open 中是已经结构化好的修饰 token 列表
- CM 虽然有修饰信息，但还没有转换成与 open 完全一致的 token-list 形式
- 当前状态：CM 行为空

`modified_siRNA_antisense_seq_list`

- 情况与上面相同
- 当前状态：CM 行为空

## CM 中未放入主 21 列表，而是保留在审计表中的字段

以下字段没有进入主合并表，但已经保留在审计表中：

- `Authorization_status`
- `Title`
- `Gene_ID`
- `SD`
- `Modification_Types_Antisense_strand`
- `Modification_locations_Antisense_strand`
- `position_Antisense_strand`
- `Modification_Types_Sense_strand`
- `Modification_locations_Sense_strand`
- `position_Sense_strand`
- `Modifications_AntiSense_strand_3_5`

对应文件：

- [merged_step1_dedup_pending_gene_target_seq.audit.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/merged_step1_dedup_pending_gene_target_seq.audit.csv)

## 当前仍需补充的内容

### 1. `gene_target_seq`

这是当前最主要、也最关键的缺失字段。

第 1 步完成后的状态：

- 仍缺 `gene_target_seq` 的行数：`42018`
- 仍缺 `gene_target_seq` 的唯一 accession 数：`36`

待补 accession 清单：

- [missing_gene_target_seq_accessions.csv](/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/missing_gene_target_seq_accessions.csv)

### 2. CM 行对应的物种信息

`gene_target_species` 目前对 CM 行仍为空。

后续可以从以下来源补充：

- 获取 transcript 序列时命中的数据库
- accession 对应的元数据

### 3. 结构化修饰 token 列表

CM 表中已经包含修饰信息，但还没有被转换成 open 数据集所使用的精确 token-list 形式：

- `modified_siRNA_sense_seq_list`
- `modified_siRNA_antisense_seq_list`

如果后续建模依赖 open 风格的修饰 token 列表，这一步仍然需要单独完成。

### 4. 实验元数据的进一步标准化

以下字段目前已经可以使用，但仍然是较简化的版本，后续如有严格建模需求，建议继续标准化：

- `cell_line_donor`
- `siRNA_concentration`
- `concentration_unit`
- `Duration_after_transfection_h`

## 第 1 步使用的去重规则

跨数据源的严格去重 key 为：

- `gene_target_ncbi_id + siRNA_sense_seq + siRNA_antisense_seq + cell_line_donor + concentration + time`

这意味着：

- 如果两边不仅是同一个 duplex，而且实验条件也一致，则 CM 中对应记录会被判为严格重叠并移除
- 如果只是同一个 accession + duplex，但实验条件不同，则保留为软重叠样本，不直接删除
