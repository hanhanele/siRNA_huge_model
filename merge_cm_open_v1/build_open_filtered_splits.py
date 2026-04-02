#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DATASET_STEM = "siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build filtered train/val/test splits from the original open dataset")
    parser.add_argument(
        "--original-split-dir",
        default="/data/design/siRNA/siRNA_score_system_huge/sirna_infer_bundle_20260306_104655/data/splits",
    )
    parser.add_argument(
        "--output-dir",
        default="/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs/training_splits_open_human_only_v1",
    )
    parser.add_argument("--dataset-stem", default=DATASET_STEM)
    parser.add_argument(
        "--global-filter-profile",
        default="human_all",
        choices=["human_all"],
        help="filter policy applied to all open rows",
    )
    return parser.parse_args()


def load_split_df(split_dir: Path, dataset_stem: str, split: str) -> pd.DataFrame:
    path = split_dir / f"{dataset_stem}.{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing original split file: {path}")
    return pd.read_csv(path, low_memory=False)


def normalize_text_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower()


def global_keep_mask(df: pd.DataFrame, profile: str) -> pd.Series:
    if profile == "human_all":
        species = normalize_text_series(df["gene_target_species"])
        return species == "homo sapiens"
    raise ValueError(f"unsupported global filter profile: {profile}")


def global_filter_description(profile: str) -> str:
    if profile == "human_all":
        return "对原始 open 的 train/val/test 全部一起过滤，只保留 gene_target_species 为 Homo sapiens 的行"
    raise ValueError(f"unsupported global filter profile: {profile}")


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


def write_split(df: pd.DataFrame, output_dir: Path, dataset_stem: str, split: str) -> Path:
    path = output_dir / f"{dataset_stem}.{split}.csv"
    df.to_csv(path, index=False)
    return path


def main() -> None:
    args = parse_args()
    original_split_dir = Path(args.original_split_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_frames = {}
    excluded_frames = {}
    for split in ["train", "val", "test"]:
        df = load_split_df(original_split_dir, args.dataset_stem, split)
        keep = global_keep_mask(df, args.global_filter_profile)
        split_frames[split] = df.loc[keep].copy().reset_index(drop=True)
        excluded_frames[split] = df.loc[~keep].copy().reset_index(drop=True)

    train_path = write_split(split_frames["train"], output_dir, args.dataset_stem, "train")
    val_path = write_split(split_frames["val"], output_dir, args.dataset_stem, "val")
    test_path = write_split(split_frames["test"], output_dir, args.dataset_stem, "test")

    excluded_paths = {}
    for split in ["train", "val", "test"]:
        path = output_dir / f"{args.dataset_stem}.{split}.excluded_global_filter.csv"
        excluded_frames[split].to_csv(path, index=False)
        excluded_paths[split] = path

    summary = {
        "dataset_stem": args.dataset_stem,
        "global_filter_profile": args.global_filter_profile,
        "global_filter_description": global_filter_description(args.global_filter_profile),
        "train_rows": int(len(split_frames["train"])),
        "val_rows": int(len(split_frames["val"])),
        "test_rows": int(len(split_frames["test"])),
        "train_excluded_rows": int(len(excluded_frames["train"])),
        "val_excluded_rows": int(len(excluded_frames["val"])),
        "test_excluded_rows": int(len(excluded_frames["test"])),
        "train_23nt_rows": int((antisense_len_series(split_frames["train"]) == 23).sum()),
        "val_23nt_rows": int((antisense_len_series(split_frames["val"]) == 23).sum()),
        "test_23nt_rows": int((antisense_len_series(split_frames["test"]) == 23).sum()),
        "paths": {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
            "train_excluded_global_filter": str(excluded_paths["train"]),
            "val_excluded_global_filter": str(excluded_paths["val"]),
            "test_excluded_global_filter": str(excluded_paths["test"]),
        },
    }

    manifest = {
        "dataset_stem": args.dataset_stem,
        "strategy": "filter the original open train/val/test splits by Homo sapiens only; keep the split boundaries unchanged",
        "global_filter_profile": args.global_filter_profile,
        "counts": {
            "train": int(len(split_frames["train"])),
            "val": int(len(split_frames["val"])),
            "test": int(len(split_frames["test"])),
            "train_excluded_global_filter": int(len(excluded_frames["train"])),
            "val_excluded_global_filter": int(len(excluded_frames["val"])),
            "test_excluded_global_filter": int(len(excluded_frames["test"])),
        },
        "paths": {
            "train": train_path.name,
            "val": val_path.name,
            "test": test_path.name,
            "train_excluded_global_filter": excluded_paths["train"].name,
            "val_excluded_global_filter": excluded_paths["val"].name,
            "test_excluded_global_filter": excluded_paths["test"].name,
        },
    }

    summary_path = output_dir / f"{args.dataset_stem}.open_filtered_summary.json"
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
                f"- 过滤说明：{global_filter_description(args.global_filter_profile)}",
                "- 不引入任何 CM 数据。",
                "- 只在原始 open 的 `train/val/test` 内部做过滤，不改变原始 split 边界。",
                "",
                "## 数量",
                "",
                f"- 训练集行数：`{len(split_frames['train'])}`",
                f"- 验证集行数：`{len(split_frames['val'])}`",
                f"- 测试集行数：`{len(split_frames['test'])}`",
                f"- train 被过滤掉的非人源行数：`{len(excluded_frames['train'])}`",
                f"- val 被过滤掉的非人源行数：`{len(excluded_frames['val'])}`",
                f"- test 被过滤掉的非人源行数：`{len(excluded_frames['test'])}`",
                "",
                "## 23nt 统计",
                "",
                f"- train 里 `23nt` 行数：`{int((antisense_len_series(split_frames['train']) == 23).sum())}`",
                f"- val 里 `23nt` 行数：`{int((antisense_len_series(split_frames['val']) == 23).sum())}`",
                f"- test 里 `23nt` 行数：`{int((antisense_len_series(split_frames['test']) == 23).sum())}`",
                "",
                "## 产物",
                "",
                f"- [train]({train_path})",
                f"- [val]({val_path})",
                f"- [test]({test_path})",
                f"- [train_excluded_global_filter]({excluded_paths['train']})",
                f"- [val_excluded_global_filter]({excluded_paths['val']})",
                f"- [test_excluded_global_filter]({excluded_paths['test']})",
                f"- [summary_json]({summary_path})",
                f"- [manifest_json]({manifest_path})",
            ]
        ),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
