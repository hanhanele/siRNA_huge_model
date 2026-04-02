#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


DATASET_STEM = "siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean"
DNA_COMPLEMENT = str.maketrans("ACGTX", "TGCAX")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare derived guide/target-window CSVs for RNA-FM extraction")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-stem", default=DATASET_STEM)
    parser.add_argument("--guide-len", type=int, default=24)
    parser.add_argument("--window-flank", type=int, default=0)
    parser.add_argument("--min-match", type=int, default=12)
    return parser.parse_args()


def clean_rna(raw: object) -> str:
    text = "" if pd.isna(raw) else str(raw).upper().replace("T", "U")
    return "".join(ch for ch in text if ch in {"A", "C", "G", "U", "X"})


def clean_dna(raw: object) -> str:
    text = "" if pd.isna(raw) else str(raw).upper().replace("U", "T")
    return "".join(ch for ch in text if ch in {"A", "C", "G", "T", "X"})


def dna_to_rna(seq: str) -> str:
    return seq.replace("T", "U")


def reverse_complement_dna(seq: str) -> str:
    return seq.translate(DNA_COMPLEMENT)[::-1]


def reverse_complement_rna(seq: str) -> str:
    return dna_to_rna(reverse_complement_dna(clean_dna(seq)))


def pad_or_crop_center(seq: str, length: int, pad_char: str = "X") -> str:
    seq = seq or ""
    if len(seq) == length:
        return seq
    if len(seq) > length:
        start = max(0, (len(seq) - length) // 2)
        return seq[start : start + length]
    pad_total = length - len(seq)
    left = pad_total // 2
    right = pad_total - left
    return pad_char * left + seq + pad_char * right


def extract_with_padding(seq: str, start: int, length: int, pad_char: str = "X") -> str:
    if length <= 0:
        return ""
    left_pad = max(0, -start)
    right_pad = max(0, start + length - len(seq))
    body = seq[max(start, 0) : min(start + length, len(seq))]
    return pad_char * left_pad + body + pad_char * right_pad


def iter_occurrences(text: str, pattern: str):
    start = text.find(pattern)
    while start >= 0:
        yield start
        start = text.find(pattern, start + 1)


def score_seed_alignment(seed: str, target: str, align_start: int) -> Dict[str, float]:
    matches = 0
    overlap = 0
    longest_exact = 0
    cur_exact = 0
    for i, ch in enumerate(seed):
        t_idx = align_start + i
        if 0 <= t_idx < len(target):
            overlap += 1
            if target[t_idx] == ch:
                matches += 1
                cur_exact += 1
                longest_exact = max(longest_exact, cur_exact)
            else:
                cur_exact = 0
        else:
            cur_exact = 0
    return {
        "matches": float(matches),
        "overlap": float(overlap),
        "longest_exact": float(longest_exact),
        "match_frac": float(matches) / float(max(overlap, 1)),
    }


def anchor_offsets(seed: str, target: str, min_match: int) -> Dict[int, int]:
    offsets: Dict[int, int] = {}
    anchor_lengths: List[int] = []
    for value in [min_match, min_match - 1, min_match - 2, 10, 9, 8]:
        if 8 <= value <= len(seed) and value not in anchor_lengths:
            anchor_lengths.append(value)
    for anchor_len in anchor_lengths:
        for anchor_start in range(len(seed) - anchor_len + 1):
            anchor = seed[anchor_start : anchor_start + anchor_len]
            for pos in iter_occurrences(target, anchor):
                align_start = pos - anchor_start
                if align_start >= len(target) or align_start + len(seed) <= 0:
                    continue
                prev = offsets.get(align_start, 0)
                if anchor_len > prev:
                    offsets[align_start] = anchor_len
    return offsets


def best_seed_alignment(seed: str, target: str, min_match: int, prefer_score: int) -> Dict[str, float] | None:
    best: Dict[str, float] | None = None
    offsets = anchor_offsets(seed, target, min_match)
    for align_start, anchor_len in offsets.items():
        stats = score_seed_alignment(seed, target, align_start)
        score = (
            stats["longest_exact"],
            stats["matches"],
            stats["match_frac"],
            float(anchor_len),
            float(prefer_score),
        )
        record = {
            "align_start": float(align_start),
            "anchor_len": float(anchor_len),
            "prefer_score": float(prefer_score),
            **stats,
            "score_0": score[0],
            "score_1": score[1],
            "score_2": score[2],
            "score_3": score[3],
            "score_4": score[4],
        }
        if best is None or score > (
            best["score_0"],
            best["score_1"],
            best["score_2"],
            best["score_3"],
            best["score_4"],
        ):
            best = record

    if best is not None:
        return best

    if not target:
        return None

    max_start = max(0, len(target) - len(seed))
    for align_start in range(max_start + 1):
        stats = score_seed_alignment(seed, target, align_start)
        score = (
            stats["matches"],
            stats["match_frac"],
            stats["longest_exact"],
            0.0,
            float(prefer_score),
        )
        record = {
            "align_start": float(align_start),
            "anchor_len": 0.0,
            "prefer_score": float(prefer_score),
            **stats,
            "score_0": score[0],
            "score_1": score[1],
            "score_2": score[2],
            "score_3": score[3],
            "score_4": score[4],
        }
        if best is None or score > (
            best["score_0"],
            best["score_1"],
            best["score_2"],
            best["score_3"],
            best["score_4"],
        ):
            best = record
    return best


def locate_target_window(
    sense_seq: str,
    antisense_seq: str,
    target_seq: str,
    guide_len: int,
    flank: int,
    min_match: int,
) -> Tuple[str, str, Dict[str, float]]:
    target_dna = clean_dna(target_seq)
    guide_seq = clean_rna(antisense_seq)
    guide_core_len = min(max(len(guide_seq), 1), guide_len)
    effective_flank = guide_core_len if flank <= 0 else flank
    target_len = guide_core_len + effective_flank * 2
    if not target_dna:
        return "X" * target_len, pad_or_crop_center(guide_seq, guide_core_len, pad_char="X"), {
            "window_found": 0.0,
            "window_exact_found": 0.0,
            "window_match_len": 0.0,
            "window_match_frac": 0.0,
            "window_anchor_len": 0.0,
            "window_start_rel": 0.0,
        }

    sense_dna = clean_dna(sense_seq)
    anti_rc_dna = reverse_complement_dna(clean_dna(antisense_seq))

    candidates: List[Tuple[str, int]] = []
    if anti_rc_dna:
        candidates.append((anti_rc_dna, 2))
    if sense_dna:
        candidates.append((sense_dna, 1))

    best: Dict[str, float] | None = None
    best_seed = ""
    for seed, prefer_score in candidates:
        if len(seed) < 8:
            continue
        record = best_seed_alignment(seed, target_dna, min_match=min_match, prefer_score=prefer_score)
        if record is None:
            continue
        score = (
            record["score_0"],
            record["score_1"],
            record["score_2"],
            record["score_3"],
            record["score_4"],
        )
        if best is None or score > (
            best["score_0"],
            best["score_1"],
            best["score_2"],
            best["score_3"],
            best["score_4"],
        ):
            best = record
            best_seed = seed

    if best is None:
        return "X" * target_len, pad_or_crop_center(guide_seq, guide_core_len, pad_char="X"), {
            "window_found": 0.0,
            "window_exact_found": 0.0,
            "window_match_len": 0.0,
            "window_match_frac": 0.0,
            "window_anchor_len": 0.0,
            "window_start_rel": 0.0,
        }

    align_start = int(best["align_start"])
    center_offset = max(0, (len(best_seed) - guide_core_len) // 2)
    core_start = align_start + center_offset
    core = extract_with_padding(target_dna, core_start, guide_core_len, pad_char="X")
    window = extract_with_padding(target_dna, core_start - effective_flank, target_len, pad_char="X")
    meta = {
        "window_found": 1.0,
        "window_exact_found": float(best["longest_exact"] >= min_match),
        "window_match_len": float(best["longest_exact"]),
        "window_match_frac": float(best["match_frac"]),
        "window_anchor_len": float(best["anchor_len"]),
        "window_start_rel": float(max(core_start, 0)) / float(max(len(target_dna), 1)),
    }
    if best_seed == sense_dna:
        guide_out = reverse_complement_rna(dna_to_rna(core))
    else:
        guide_out = pad_or_crop_center(guide_seq, guide_core_len, pad_char="X")
    return dna_to_rna(window), guide_out, meta


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        path = data_dir / f"{args.dataset_stem}.{split}.csv"
        df = pd.read_csv(path, low_memory=False)
        guide_seqs = []
        target_windows = []
        window_found = []
        window_exact_found = []
        window_match_len = []
        window_match_frac = []
        window_anchor_len = []
        window_start_rel = []
        for _, row in df.iterrows():
            target_window, guide_seq, meta = locate_target_window(
                clean_rna(row["siRNA_sense_seq"]),
                clean_rna(row["siRNA_antisense_seq"]),
                row["gene_target_seq"],
                guide_len=args.guide_len,
                flank=args.window_flank,
                min_match=args.min_match,
            )
            guide_seqs.append(guide_seq)
            target_windows.append(target_window)
            window_found.append(meta["window_found"])
            window_exact_found.append(meta["window_exact_found"])
            window_match_len.append(meta["window_match_len"])
            window_match_frac.append(meta["window_match_frac"])
            window_anchor_len.append(meta["window_anchor_len"])
            window_start_rel.append(meta["window_start_rel"])

        out = pd.DataFrame(
            {
                "id": df["id"].to_numpy(),
                "guide_seq": guide_seqs,
                "target_window": target_windows,
                "transcript_seq": [clean_rna(x) for x in df["gene_target_seq"].tolist()],
                "window_found": window_found,
                "window_exact_found": window_exact_found,
                "window_match_len": window_match_len,
                "window_match_frac": window_match_frac,
                "window_anchor_len": window_anchor_len,
                "window_start_rel": window_start_rel,
                "gene_target_ncbi_id": df["gene_target_ncbi_id"].astype(str).to_numpy(),
                "mRNA_remaining_pct": df["mRNA_remaining_pct"].to_numpy(),
            }
        )
        out_path = out_dir / f"{args.dataset_stem}.{split}.oligoformer_inputs.csv"
        out.to_csv(out_path, index=False)
        print(f"[ok] wrote {out_path} rows={len(out)}")


if __name__ == "__main__":
    main()
