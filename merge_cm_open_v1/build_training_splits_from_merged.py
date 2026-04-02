#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DATASET_STEM = "siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build train/val/test splits from merged open+CM table")
    parser.add_argument(
        "--merged-csv",
        default="/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/gggenome_fill_v3/merged_step2_with_gggenome_gene_target_seq.csv",
    )
    parser.add_argument(
        "--original-split-dir",
        default="/data/design/siRNA/siRNA_score_system_huge/sirna_infer_bundle_20260306_104655/data/splits",
    )
    parser.add_argument(
        "--output-dir",
        default="/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_holdout_v1",
    )
    parser.add_argument("--dataset-stem", default=DATASET_STEM)
    parser.add_argument(
        "--global-filter-profile",
        default="none",
        choices=["none", "human_all"],
        help="filter policy applied to both open and CM rows",
    )
    parser.add_argument(
        "--cm-filter-profile",
        default="all_nonleaking",
        choices=["all_nonleaking", "human_invitro_hepatocyte"],
        help="filter policy for CM rows before adding them into train",
    )
    return parser.parse_args()


def load_split_df(split_dir: Path, dataset_stem: str, split: str) -> pd.DataFrame:
    path = split_dir / f"{dataset_stem}.{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing original split file: {path}")
    return pd.read_csv(path, low_memory=False)


def antisense_len_series(df: pd.DataFrame) -> pd.Series:
    return (
        df["siRNA_antisense_seq"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.replace("T", "U")
        .str.replace(r"[^ACGU]", "", regex=True)
        .str.len()
    )


def normalize_text_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower()


def cm_keep_mask(cm_df: pd.DataFrame, profile: str) -> pd.Series:
    if profile == "all_nonleaking":
        return pd.Series(True, index=cm_df.index)

    if profile == "human_invitro_hepatocyte":
        species = normalize_text_series(cm_df["gene_target_species"])
        cells = normalize_text_series(cm_df["cell_line_donor"])
        allowed_cells = {
            "hep3b",
            "hep3b cells",
            "hepg2",
            "hepg2 cells",
            "huh7",
            "huh-7",
            "primary human hepatocytes",
        }
        return (species == "homo sapiens") & cells.isin(allowed_cells)

    raise ValueError(f"unsupported cm filter profile: {profile}")


def global_keep_mask(df: pd.DataFrame, profile: str) -> pd.Series:
    if profile == "none":
        return pd.Series(True, index=df.index)
    if profile == "human_all":
        species = normalize_text_series(df["gene_target_species"])
        return species == "homo sapiens"
    raise ValueError(f"unsupported global filter profile: {profile}")


def cm_filter_description(profile: str) -> str:
    if profile == "all_nonleaking":
        return "保留所有不与原始 val/test group 泄漏的 CM 行"
    if profile == "human_invitro_hepatocyte":
        return "只保留人源、体外、肝相关 CM 行；当前允许的 cell_line_donor 为 Hep3B / HepG2 / Huh7 / Primary human hepatocytes"
    raise ValueError(f"unsupported cm filter profile: {profile}")


def global_filter_description(profile: str) -> str:
    if profile == "none":
        return "不对 open 和 CM 做统一过滤"
    if profile == "human_all":
        return "对 open 和 CM 全部一起过滤，只保留 gene_target_species 为 Homo sapiens 的行"
    raise ValueError(f"unsupported global filter profile: {profile}")


def write_split(df: pd.DataFrame, output_dir: Path, dataset_stem: str, split: str) -> Path:
    path = output_dir / f"{dataset_stem}.{split}.csv"
    df.to_csv(path, index=False)
    return path


def main() -> None:
    args = parse_args()
    merged_csv = Path(args.merged_csv)
    original_split_dir = Path(args.original_split_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    merged = pd.read_csv(merged_csv, low_memory=False)
    merged["id_str"] = merged["id"].astype(str)
    merged["is_cm"] = merged["id_str"].str.startswith("cm::")

    train_ref = load_split_df(original_split_dir, args.dataset_stem, "train")
    val_ref = load_split_df(original_split_dir, args.dataset_stem, "val")
    test_ref = load_split_df(original_split_dir, args.dataset_stem, "test")
    train_ref = train_ref.loc[global_keep_mask(train_ref, args.global_filter_profile)].copy().reset_index(drop=True)
    val_ref = val_ref.loc[global_keep_mask(val_ref, args.global_filter_profile)].copy().reset_index(drop=True)
    test_ref = test_ref.loc[global_keep_mask(test_ref, args.global_filter_profile)].copy().reset_index(drop=True)

    train_ref["id_str"] = train_ref["id"].astype(str)
    val_ref["id_str"] = val_ref["id"].astype(str)
    test_ref["id_str"] = test_ref["id"].astype(str)

    id_to_split = {}
    for split_name, ref in [("train", train_ref), ("val", val_ref), ("test", test_ref)]:
        for row_id in ref["id_str"].tolist():
            id_to_split[row_id] = split_name

    val_groups = set(val_ref["gene_target_ncbi_id"].astype(str))
    test_groups = set(test_ref["gene_target_ncbi_id"].astype(str))
    holdout_groups = val_groups | test_groups

    open_mask = ~merged["is_cm"]
    merged.loc[open_mask, "assigned_split"] = "excluded_global_filter"
    open_pass_global = global_keep_mask(merged.loc[open_mask].copy(), args.global_filter_profile)
    merged.loc[open_mask & open_pass_global, "assigned_split"] = merged.loc[open_mask & open_pass_global, "id_str"].map(id_to_split)
    missing_open = merged.loc[open_mask & open_pass_global & merged["assigned_split"].isna(), ["id"]]
    if not missing_open.empty:
        raise ValueError(f"found open rows missing original split assignment: {len(missing_open)}")

    cm_mask = merged["is_cm"]
    cm_pass_global = global_keep_mask(merged.loc[cm_mask].copy(), args.global_filter_profile)
    cm_pass_filter = cm_keep_mask(merged.loc[cm_mask].copy(), args.cm_filter_profile)
    cm_group = merged.loc[cm_mask, "gene_target_ncbi_id"].astype(str)
    cm_holdout_overlap = cm_group.isin(holdout_groups)
    merged.loc[cm_mask, "assigned_split"] = "excluded_global_filter"
    merged.loc[cm_mask & cm_pass_global, "assigned_split"] = "excluded_cm_filter"
    merged.loc[cm_mask & cm_pass_global & cm_pass_filter & cm_holdout_overlap, "assigned_split"] = "excluded_holdout_overlap"
    merged.loc[cm_mask & cm_pass_global & cm_pass_filter & ~cm_holdout_overlap, "assigned_split"] = "train"

    train_df = merged.loc[merged["assigned_split"] == "train"].drop(columns=["id_str", "is_cm", "assigned_split"])
    val_df = merged.loc[merged["assigned_split"] == "val"].drop(columns=["id_str", "is_cm", "assigned_split"])
    test_df = merged.loc[merged["assigned_split"] == "test"].drop(columns=["id_str", "is_cm", "assigned_split"])
    excluded_df = merged.loc[merged["assigned_split"] == "excluded_holdout_overlap"].drop(
        columns=["id_str", "is_cm", "assigned_split"]
    )
    filtered_out_df = merged.loc[merged["assigned_split"] == "excluded_cm_filter"].drop(
        columns=["id_str", "is_cm", "assigned_split"]
    )
    global_filtered_out_df = merged.loc[merged["assigned_split"] == "excluded_global_filter"].drop(
        columns=["id_str", "is_cm", "assigned_split"]
    )

    train_path = write_split(train_df, output_dir, args.dataset_stem, "train")
    val_path = write_split(val_df, output_dir, args.dataset_stem, "val")
    test_path = write_split(test_df, output_dir, args.dataset_stem, "test")
    excluded_path = output_dir / f"{args.dataset_stem}.excluded_holdout_overlap.csv"
    excluded_df.to_csv(excluded_path, index=False)
    filtered_out_path = output_dir / f"{args.dataset_stem}.excluded_cm_filter.csv"
    filtered_out_df.to_csv(filtered_out_path, index=False)
    global_filtered_out_path = output_dir / f"{args.dataset_stem}.excluded_global_filter.csv"
    global_filtered_out_df.to_csv(global_filtered_out_path, index=False)

    summary = {
        "dataset_stem": args.dataset_stem,
        "global_filter_profile": args.global_filter_profile,
        "global_filter_description": global_filter_description(args.global_filter_profile),
        "cm_filter_profile": args.cm_filter_profile,
        "cm_filter_description": cm_filter_description(args.cm_filter_profile),
        "merged_rows": int(len(merged)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "excluded_holdout_overlap_rows": int(len(excluded_df)),
        "excluded_cm_filter_rows": int(len(filtered_out_df)),
        "excluded_global_filter_rows": int(len(global_filtered_out_df)),
        "train_cm_rows": int(train_df["id"].astype(str).str.startswith("cm::").sum()),
        "val_cm_rows": int(val_df["id"].astype(str).str.startswith("cm::").sum()),
        "test_cm_rows": int(test_df["id"].astype(str).str.startswith("cm::").sum()),
        "train_23nt_rows": int((antisense_len_series(train_df) == 23).sum()),
        "val_23nt_rows": int((antisense_len_series(val_df) == 23).sum()),
        "test_23nt_rows": int((antisense_len_series(test_df) == 23).sum()),
        "holdout_groups": int(len(holdout_groups)),
        "excluded_holdout_overlap_groups": int(excluded_df["gene_target_ncbi_id"].astype(str).nunique())
        if len(excluded_df) > 0
        else 0,
        "excluded_cm_filter_groups": int(filtered_out_df["gene_target_ncbi_id"].astype(str).nunique())
        if len(filtered_out_df) > 0
        else 0,
        "excluded_global_filter_groups": int(global_filtered_out_df["gene_target_ncbi_id"].astype(str).nunique())
        if len(global_filtered_out_df) > 0
        else 0,
        "paths": {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
            "excluded_holdout_overlap": str(excluded_path),
            "excluded_cm_filter": str(filtered_out_path),
            "excluded_global_filter": str(global_filtered_out_path),
        },
    }

    manifest = {
        "dataset_stem": args.dataset_stem,
        "strategy": "keep original val/test fixed; assign filtered non-leaking CM rows to train; exclude CM rows failing the filter or overlapping original val/test groups",
        "global_filter_profile": args.global_filter_profile,
        "cm_filter_profile": args.cm_filter_profile,
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "excluded_holdout_overlap": int(len(excluded_df)),
            "excluded_cm_filter": int(len(filtered_out_df)),
            "excluded_global_filter": int(len(global_filtered_out_df)),
        },
        "paths": {
            "train": train_path.name,
            "val": val_path.name,
            "test": test_path.name,
            "excluded_holdout_overlap": excluded_path.name,
            "excluded_cm_filter": filtered_out_path.name,
            "excluded_global_filter": global_filtered_out_path.name,
        },
    }

    summary_path = output_dir / f"{args.dataset_stem}.merged_training_summary.json"
    manifest_path = output_dir / f"{args.dataset_stem}.split_manifest.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    md_path = output_dir / "TRAINING_SPLIT_SUMMARY.md"
    md_path.write_text(
        "\n".join(
            [
                "# 训练切分总结",
                "",
                "## 切分策略",
                "",
                f"- 全局过滤 profile：`{args.global_filter_profile}`",
                f"- 全局过滤说明：{global_filter_description(args.global_filter_profile)}",
                "- 在通过全局过滤后，保留原始 open 数据集的 `val/test` 作为固定外部评估集。",
                "- 在通过全局过滤后，原始 open 的 `train` 继续保留在训练集。",
                f"- CM 过滤 profile：`{args.cm_filter_profile}`",
                f"- 过滤说明：{cm_filter_description(args.cm_filter_profile)}",
                "- 新增 CM 样本中，只有同时满足过滤规则且其 `gene_target_ncbi_id` 不与原始 `val/test` group 重叠的行，才并入训练集。",
                "- 与原始 `val/test` group 重叠的 CM 行不参与训练，单独写入 holdout overlap 排除文件。",
                "- 不满足全局过滤规则的行，单独写入 global filter 排除文件。",
                "- 不满足本次 CM 过滤规则的行，单独写入 filter 排除文件。",
                "",
                "## 数量",
                "",
                f"- 合并总行数：`{len(merged)}`",
                f"- 训练集行数：`{len(train_df)}`",
                f"- 验证集行数：`{len(val_df)}`",
                f"- 测试集行数：`{len(test_df)}`",
                f"- 排除的 holdout overlap 行数：`{len(excluded_df)}`",
                f"- 被全局过滤规则排除的行数：`{len(global_filtered_out_df)}`",
                f"- 被 CM 过滤规则排除的行数：`{len(filtered_out_df)}`",
                f"- 新增并入训练集的 CM 行数：`{int(train_df['id'].astype(str).str.startswith('cm::').sum())}`",
                "",
                "## 23nt 统计",
                "",
                f"- train 里 `23nt` 行数：`{int((antisense_len_series(train_df) == 23).sum())}`",
                f"- val 里 `23nt` 行数：`{int((antisense_len_series(val_df) == 23).sum())}`",
                f"- test 里 `23nt` 行数：`{int((antisense_len_series(test_df) == 23).sum())}`",
                "",
                "## 产物",
                "",
                f"- [train]({train_path})",
                f"- [val]({val_path})",
                f"- [test]({test_path})",
                f"- [excluded_holdout_overlap]({excluded_path})",
                f"- [excluded_global_filter]({global_filtered_out_path})",
                f"- [excluded_cm_filter]({filtered_out_path})",
                f"- [summary_json]({summary_path})",
                f"- [manifest_json]({manifest_path})",
            ]
        ),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
