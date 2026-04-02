#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd


OPEN_COLUMNS = [
    "id",
    "publication_id",
    "gene_target_symbol_name",
    "gene_target_ncbi_id",
    "gene_target_species",
    "siRNA_duplex_id",
    "siRNA_sense_seq",
    "siRNA_antisense_seq",
    "cell_line_donor",
    "animal_model",
    "siRNA_concentration",
    "concentration_unit",
    "Transfection_method",
    "Duration_after_transfection_h",
    "modified_siRNA_sense_seq",
    "modified_siRNA_antisense_seq",
    "modified_siRNA_sense_seq_list",
    "modified_siRNA_antisense_seq_list",
    "gene_target_seq",
    "mRNA_remaining_pct",
    "print_error_flag",
]

AUDIT_EXTRA_COLS = [
    "source_dataset",
    "source_row_id",
    "strict_overlap_key",
    "acc_duplex_key",
    "cm_strict_overlap",
    "cm_acc_duplex_overlap",
    "open_strict_overlap",
    "open_acc_duplex_overlap",
    "gene_target_seq_source",
    "cm_patent_id",
    "cm_authorization_status",
    "cm_title",
    "cm_gene_id",
    "cm_inhibition_raw",
    "cm_sd",
    "cm_modification_types_antisense",
    "cm_modification_locations_antisense",
    "cm_position_antisense",
    "cm_modification_types_sense",
    "cm_modification_locations_sense",
    "cm_position_sense",
    "cm_modifications_antisense_3_5",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step1 merge for CM + open siRNA tables")
    parser.add_argument(
        "--cm-path",
        default="/data/design/siRNA/siRNA_score_system_huge/data/CMsiRNA_data_update.tsv",
    )
    parser.add_argument(
        "--open-path",
        default="/data/design/siRNA/siRNA_score_system_huge/data/siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="/data/design/siRNA/siRNA_score_system_huge/merge_cm_open_v1/outputs",
    )
    return parser.parse_args()


def clean_seq(raw: object) -> str:
    if pd.isna(raw):
        return ""
    seq = str(raw).upper().replace("T", "U")
    return "".join(ch for ch in seq if ch in {"A", "C", "G", "U", "X"})


def clean_text(raw: object) -> str:
    if pd.isna(raw):
        return ""
    return str(raw).strip()


def clean_cell(raw: object) -> str:
    return " ".join(clean_text(raw).lower().split())


def clean_time_text(raw: object) -> str:
    text = clean_text(raw).lower()
    if not text:
        return ""
    text = text.replace("hours", "h").replace("hour", "h").replace("hrs", "h").replace("hr", "h")
    text = text.replace(" ", "")
    return text


def parse_hours(raw: object) -> float | None:
    text = clean_time_text(raw)
    if not text:
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
    if not m:
        return None
    return float(m.group(1))


def parse_concentration_text(raw: object) -> Tuple[float | None, str]:
    text = clean_text(raw)
    if not text:
        return None, ""
    compact = text.replace(" ", "")
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)([A-Za-zµμuMnmNpPkK]+)$", compact)
    if not m:
        num_match = re.search(r"([0-9]+(?:\.[0-9]+)?)", compact)
        unit = compact[num_match.end() :] if num_match else ""
        return (float(num_match.group(1)) if num_match else None), unit
    return float(m.group(1)), m.group(2)


def format_conc_for_key(value: float | None, unit: str) -> str:
    if value is None:
        return ""
    return f"{value:g}{unit.strip().lower()}"


def accession_gene_seq_map(open_df: pd.DataFrame) -> Tuple[Dict[str, str], Dict[str, int]]:
    conflicts: Dict[str, int] = {}
    mapping: Dict[str, str] = {}
    grouped = open_df.groupby("gene_target_ncbi_id")["gene_target_seq"]
    for acc, series in grouped:
        cleaned = [clean_text(x) for x in series.tolist() if clean_text(x)]
        if not cleaned:
            continue
        counts = pd.Series(cleaned).value_counts()
        mapping[str(acc)] = str(counts.index[0])
        if len(counts) > 1:
            conflicts[str(acc)] = int(len(counts))
    return mapping, conflicts


def strict_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["gene_target_ncbi_id_norm"]
        + "||"
        + df["siRNA_sense_seq_norm"]
        + "||"
        + df["siRNA_antisense_seq_norm"]
        + "||"
        + df["cell_line_donor_norm"]
        + "||"
        + df["concentration_norm"]
        + "||"
        + df["duration_norm"]
    )


def acc_duplex_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["gene_target_ncbi_id_norm"]
        + "||"
        + df["siRNA_sense_seq_norm"]
        + "||"
        + df["siRNA_antisense_seq_norm"]
    )


def normalize_open(open_raw: pd.DataFrame) -> pd.DataFrame:
    out = open_raw.copy()
    out["id"] = out["id"].astype(str)
    out["source_dataset"] = "open"
    out["source_row_id"] = out["id"]
    out["gene_target_ncbi_id_norm"] = out["gene_target_ncbi_id"].map(clean_text)
    out["siRNA_sense_seq_norm"] = out["siRNA_sense_seq"].map(clean_seq)
    out["siRNA_antisense_seq_norm"] = out["siRNA_antisense_seq"].map(clean_seq)
    out["cell_line_donor_norm"] = out["cell_line_donor"].map(clean_cell)
    out["concentration_norm"] = [
        format_conc_for_key(v if not pd.isna(v) else None, clean_text(u))
        for v, u in zip(out["siRNA_concentration"], out["concentration_unit"])
    ]
    out["duration_norm"] = out["Duration_after_transfection_h"].map(lambda x: "" if pd.isna(x) else f"{float(x):g}h")
    out["gene_target_seq_source"] = np.where(
        out["gene_target_seq"].fillna("").astype(str).str.len() > 0,
        "open_original",
        "missing",
    )
    return out


def normalize_cm(cm_raw: pd.DataFrame, acc_to_gene_seq: Dict[str, str]) -> pd.DataFrame:
    conc_pairs = cm_raw["Concentration"].map(parse_concentration_text)
    si_conc = [pair[0] for pair in conc_pairs]
    conc_unit = [pair[1] for pair in conc_pairs]
    gene_acc = cm_raw["Accession_number"].map(clean_text)
    gene_seq = gene_acc.map(lambda acc: acc_to_gene_seq.get(acc, ""))

    out = pd.DataFrame(
        {
            "id": cm_raw["ID"].map(lambda x: f"cm::{clean_text(x)}"),
            "publication_id": cm_raw["patent_ID"].map(clean_text),
            "gene_target_symbol_name": cm_raw["Target_Gene"].map(clean_text),
            "gene_target_ncbi_id": gene_acc,
            "gene_target_species": "",
            "siRNA_duplex_id": cm_raw["The_name_of_double_helix"].map(clean_text),
            "siRNA_sense_seq": cm_raw["Sense_seqence"].map(clean_seq),
            "siRNA_antisense_seq": cm_raw["Antisense_seqence"].map(clean_seq),
            "cell_line_donor": cm_raw["Cell_Type"].map(clean_text),
            "animal_model": "",
            "siRNA_concentration": si_conc,
            "concentration_unit": conc_unit,
            "Transfection_method": "",
            "Duration_after_transfection_h": cm_raw["Time_of_administration"].map(parse_hours),
            "modified_siRNA_sense_seq": cm_raw["Modifications_sense_strand"].map(clean_text),
            "modified_siRNA_antisense_seq": cm_raw["Modifications_AntiSense_strand"].map(clean_text),
            "modified_siRNA_sense_seq_list": "",
            "modified_siRNA_antisense_seq_list": "",
            "gene_target_seq": gene_seq,
            "mRNA_remaining_pct": 100.0 - pd.to_numeric(cm_raw["Inhibition"], errors="coerce"),
            "print_error_flag": 0,
            "source_dataset": "cm",
            "source_row_id": cm_raw["ID"].map(clean_text),
            "cm_patent_id": cm_raw["patent_ID"].map(clean_text),
            "cm_authorization_status": cm_raw["Authorization_status"].map(clean_text),
            "cm_title": cm_raw["Title"].map(clean_text),
            "cm_gene_id": cm_raw["Gene_ID"].map(clean_text),
            "cm_inhibition_raw": pd.to_numeric(cm_raw["Inhibition"], errors="coerce"),
            "cm_sd": pd.to_numeric(cm_raw["SD"], errors="coerce"),
            "cm_modification_types_antisense": cm_raw["Modification_Types_Antisense_strand"].map(clean_text),
            "cm_modification_locations_antisense": cm_raw["Modification_locations_Antisense_strand"].map(clean_text),
            "cm_position_antisense": cm_raw["position_Antisense_strand"].map(clean_text),
            "cm_modification_types_sense": cm_raw["Modification_Types_Sense_strand"].map(clean_text),
            "cm_modification_locations_sense": cm_raw["Modification_locations_Sense_strand"].map(clean_text),
            "cm_position_sense": cm_raw["position_Sense_strand"].map(clean_text),
            "cm_modifications_antisense_3_5": cm_raw["Modifications_AntiSense_strand_3_5"].map(clean_text),
        }
    )
    out["gene_target_ncbi_id_norm"] = out["gene_target_ncbi_id"].map(clean_text)
    out["siRNA_sense_seq_norm"] = out["siRNA_sense_seq"].map(clean_seq)
    out["siRNA_antisense_seq_norm"] = out["siRNA_antisense_seq"].map(clean_seq)
    out["cell_line_donor_norm"] = out["cell_line_donor"].map(clean_cell)
    out["concentration_norm"] = [format_conc_for_key(v, u) for v, u in zip(out["siRNA_concentration"], out["concentration_unit"])]
    out["duration_norm"] = out["Duration_after_transfection_h"].map(lambda x: "" if pd.isna(x) else f"{float(x):g}h")
    out["gene_target_seq_source"] = np.where(
        out["gene_target_seq"].fillna("").astype(str).str.len() > 0,
        "filled_from_open_accession",
        "pending_gggenome",
    )
    return out


def add_overlap_flags(base: pd.DataFrame, other_strict: set[str], other_acc_duplex: set[str], prefix: str) -> pd.DataFrame:
    out = base.copy()
    out[f"{prefix}_strict_overlap"] = out["strict_overlap_key"].isin(other_strict)
    out[f"{prefix}_acc_duplex_overlap"] = out["acc_duplex_key"].isin(other_acc_duplex)
    return out


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    open_raw = pd.read_csv(args.open_path, low_memory=False)
    cm_raw = pd.read_csv(args.cm_path, sep="\t", low_memory=False)

    acc_to_gene_seq, acc_conflicts = accession_gene_seq_map(open_raw)
    open_df = normalize_open(open_raw)
    cm_df = normalize_cm(cm_raw, acc_to_gene_seq=acc_to_gene_seq)

    open_df["strict_overlap_key"] = strict_key(open_df)
    open_df["acc_duplex_key"] = acc_duplex_key(open_df)
    cm_df["strict_overlap_key"] = strict_key(cm_df)
    cm_df["acc_duplex_key"] = acc_duplex_key(cm_df)

    open_strict = set(open_df["strict_overlap_key"].drop_duplicates().tolist())
    cm_strict = set(cm_df["strict_overlap_key"].drop_duplicates().tolist())
    open_acc_duplex = set(open_df["acc_duplex_key"].drop_duplicates().tolist())
    cm_acc_duplex = set(cm_df["acc_duplex_key"].drop_duplicates().tolist())

    open_df = add_overlap_flags(open_df, cm_strict, cm_acc_duplex, "cm")
    cm_df = add_overlap_flags(cm_df, open_strict, open_acc_duplex, "open")

    cm_removed_strict = cm_df.loc[cm_df["open_strict_overlap"]].copy()
    cm_kept = cm_df.loc[~cm_df["open_strict_overlap"]].copy()

    merged = pd.concat([open_df, cm_kept], axis=0, ignore_index=True, sort=False)

    missing_gene_seq_mask = merged["gene_target_seq"].fillna("").astype(str).str.len() == 0
    merged.loc[missing_gene_seq_mask, "gene_target_seq_source"] = "pending_gggenome"

    merged_main = merged.copy()
    for col in OPEN_COLUMNS:
        if col not in merged_main.columns:
            merged_main[col] = ""
    merged_main = merged_main[OPEN_COLUMNS].copy()

    merged_audit = merged.copy()
    for col in OPEN_COLUMNS + AUDIT_EXTRA_COLS:
        if col not in merged_audit.columns:
            merged_audit[col] = ""
    merged_audit = merged_audit[OPEN_COLUMNS + AUDIT_EXTRA_COLS].copy()

    strict_overlap_pairs = cm_removed_strict.merge(
        open_df[
            [
                "source_row_id",
                "strict_overlap_key",
                "acc_duplex_key",
                "gene_target_ncbi_id",
                "siRNA_sense_seq",
                "siRNA_antisense_seq",
                "cell_line_donor",
                "siRNA_concentration",
                "concentration_unit",
                "Duration_after_transfection_h",
                "mRNA_remaining_pct",
            ]
        ].rename(columns={"source_row_id": "open_source_row_id", "mRNA_remaining_pct": "open_mRNA_remaining_pct"}),
        on="strict_overlap_key",
        how="left",
    )

    soft_overlap_keys = sorted(cm_acc_duplex & open_acc_duplex)
    soft_overlap_pairs = pd.DataFrame({"acc_duplex_key": soft_overlap_keys})
    if not soft_overlap_pairs.empty:
        parts = soft_overlap_pairs["acc_duplex_key"].str.split(r"\|\|", expand=True)
        soft_overlap_pairs["gene_target_ncbi_id"] = parts[0]
        soft_overlap_pairs["siRNA_sense_seq"] = parts[1]
        soft_overlap_pairs["siRNA_antisense_seq"] = parts[2]
        cm_counts = cm_df.groupby("acc_duplex_key").size().rename("cm_rows")
        open_counts = open_df.groupby("acc_duplex_key").size().rename("open_rows")
        soft_overlap_pairs = soft_overlap_pairs.merge(cm_counts, on="acc_duplex_key", how="left").merge(
            open_counts, on="acc_duplex_key", how="left"
        )

    missing_accessions = merged.loc[merged["gene_target_seq_source"] == "pending_gggenome", "gene_target_ncbi_id"].dropna().astype(str).str.strip()
    missing_accessions = sorted({acc for acc in missing_accessions if acc})
    missing_accessions_df = pd.DataFrame({"gene_target_ncbi_id": missing_accessions})

    summary = {
        "open_rows": int(len(open_df)),
        "cm_rows": int(len(cm_df)),
        "cm_rows_removed_by_strict_overlap": int(len(cm_removed_strict)),
        "cm_rows_kept": int(len(cm_kept)),
        "merged_rows": int(len(merged_main)),
        "strict_overlap_unique_keys": int(len(open_strict & cm_strict)),
        "acc_duplex_overlap_unique_keys": int(len(soft_overlap_keys)),
        "pending_gggenome_rows": int((merged["gene_target_seq_source"] == "pending_gggenome").sum()),
        "pending_gggenome_unique_accessions": int(len(missing_accessions)),
        "open_accession_conflicts": int(len(acc_conflicts)),
    }

    merged_path = output_dir / "merged_step1_dedup_pending_gene_target_seq.csv"
    merged_audit_path = output_dir / "merged_step1_dedup_pending_gene_target_seq.audit.csv"
    strict_overlap_path = output_dir / "strict_overlap_removed_cm_rows.csv"
    soft_overlap_path = output_dir / "soft_overlap_acc_duplex_keys.csv"
    missing_acc_path = output_dir / "missing_gene_target_seq_accessions.csv"
    summary_path = output_dir / "summary_step1.json"

    merged_main.to_csv(merged_path, index=False)
    merged_audit.to_csv(merged_audit_path, index=False)
    strict_overlap_pairs.to_csv(strict_overlap_path, index=False)
    soft_overlap_pairs.to_csv(soft_overlap_path, index=False)
    missing_accessions_df.to_csv(missing_acc_path, index=False)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[ok] merged table: {merged_path}")
    print(f"[ok] merged audit table: {merged_audit_path}")
    print(f"[ok] strict overlap rows: {strict_overlap_path}")
    print(f"[ok] soft overlap keys: {soft_overlap_path}")
    print(f"[ok] pending gggenome accession list: {missing_acc_path}")


if __name__ == "__main__":
    main()
