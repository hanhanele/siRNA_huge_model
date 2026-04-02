#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RNA-FM 特征提取脚本：从 CSV 中读取序列列，生成每行的向量表示并保存为 npz。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from urllib.error import HTTPError, URLError
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch


ALLOWED_TOKENS = set("ACGURYKMSWBDHVN-")
RNA_MODEL_URL = "https://proj.cse.cuhk.edu.hk/rnafm/api/download?filename=RNA-FM_pretrained.pth"
MRNA_MODEL_URL = "https://proj.cse.cuhk.edu.hk/rnafm/api/download?filename=file_mRNA-FM_pretrained.pth"

COMPLEMENT_MAP = {
    "A": "U",
    "C": "G",
    "G": "C",
    "U": "A",
    "R": "Y",
    "Y": "R",
    "K": "M",
    "M": "K",
    "S": "S",
    "W": "W",
    "B": "V",
    "D": "H",
    "H": "D",
    "V": "B",
    "N": "N",
    "-": "-",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 RNA-FM 提取序列特征，并输出 npz 文件（含 ids 与 embeddings）。"
    )
    parser.add_argument("--input", required=True, help="输入 CSV 路径")
    parser.add_argument("--output-dir", required=True, help="输出目录")
    parser.add_argument(
        "--seq-cols",
        default="siRNA_sense_seq,siRNA_antisense_seq",
        help="要提取的序列列名，逗号分隔",
    )
    parser.add_argument("--id-col", default="id", help="行标识列名")
    parser.add_argument("--batch-size", type=int, default=64, help="批大小")
    parser.add_argument(
        "--pooling",
        choices=["mean", "cls"],
        default="mean",
        help="序列 pooling 方式",
    )
    parser.add_argument(
        "--repr-layer",
        default="last",
        help="使用的层（整数或 last）",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="设备: cpu 或 cuda",
    )
    parser.add_argument(
        "--long-seq-mode",
        choices=["error", "truncate"],
        default="error",
        help="超长序列处理策略",
    )
    parser.add_argument(
        "--torch-home",
        default="data/cache/torch",
        help="Torch 缓存目录（建议放仓库内）",
    )
    parser.add_argument(
        "--model-path",
        default="",
        help="本地 RNA-FM 权重路径（可选）",
    )
    parser.add_argument(
        "--model-url",
        default=RNA_MODEL_URL,
        help="RNA-FM 权重下载地址",
    )
    parser.add_argument(
        "--mrna-col",
        default="",
        help="mRNA 序列列名（为空则跳过 mRNA 特征）",
    )
    parser.add_argument(
        "--align-sirna-col",
        default="siRNA_antisense_seq",
        help="用于对齐的 siRNA 序列列名（优先使用）",
    )
    parser.add_argument(
        "--align-fallback-col",
        default="siRNA_sense_seq",
        help="对齐失败时的备选 siRNA 序列列名",
    )
    parser.add_argument(
        "--max-mismatch",
        type=int,
        default=1,
        help="允许的最大 mismatch 数量",
    )
    parser.add_argument(
        "--mrna-window",
        type=int,
        default=100,
        help="mRNA 窗口上下游长度（±N nt）",
    )
    parser.add_argument(
        "--mrna-model",
        choices=["rnafm", "mrnafm"],
        default="rnafm",
        help="mRNA 特征使用的模型类型",
    )
    parser.add_argument(
        "--mrna-model-path",
        default="",
        help="本地 mRNA-FM 权重路径（可选）",
    )
    parser.add_argument(
        "--mrna-model-url",
        default=MRNA_MODEL_URL,
        help="mRNA-FM 权重下载地址",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已存在的输出文件",
    )
    return parser.parse_args()


def clean_sequence(raw: str | None) -> Tuple[str | None, bool]:
    if raw is None:
        return None, False
    s = str(raw).strip()
    if s == "":
        return None, False
    s = re.sub(r"\s+", "", s.upper())
    s = s.replace("T", "U")
    invalid = False
    cleaned = []
    for ch in s:
        if ch in ALLOWED_TOKENS:
            cleaned.append(ch)
        else:
            cleaned.append("N")
            invalid = True
    return "".join(cleaned), invalid


def resolve_repr_layer(model, repr_layer: str) -> int:
    if repr_layer == "last":
        return int(model.num_layers)
    try:
        return int(repr_layer)
    except ValueError as exc:
        raise ValueError(f"无效 repr-layer: {repr_layer}") from exc


def embed_sequences(
    model,
    alphabet,
    sequences: List[str],
    device: str,
    batch_size: int,
    repr_layer: int,
    pooling: str,
) -> Dict[str, np.ndarray]:
    batch_converter = alphabet.get_batch_converter()
    model.eval()
    model.to(device)
    embeddings: Dict[str, np.ndarray] = {}

    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            batch_data = [(str(i), s) for i, s in enumerate(batch)]
            _, _, tokens = batch_converter(batch_data)
            tokens = tokens.to(device)
            out = model(tokens, repr_layers=[repr_layer], return_contacts=False)
            reps = out["representations"][repr_layer].cpu()
            token_lens = (tokens != alphabet.padding_idx).sum(1).cpu().tolist()

            for i, seq in enumerate(batch):
                if pooling == "cls":
                    vec = reps[i, 0].float().numpy()
                else:
                    seq_len = token_lens[i]
                    start_idx = 1 if alphabet.prepend_bos else 0
                    end_idx = seq_len - 1 if alphabet.append_eos else seq_len
                    vec = reps[i, start_idx:end_idx].mean(0).float().numpy()
                embeddings[seq] = vec

    return embeddings


def reverse_complement_rna(seq: str) -> str:
    return "".join(COMPLEMENT_MAP.get(base, "N") for base in reversed(seq))


def find_best_match(haystack: str, needle: str, max_mismatch: int) -> Tuple[int | None, int | None, int]:
    if not haystack or not needle:
        return None, None, 0
    if len(needle) > len(haystack):
        return None, None, 0

    best_pos = None
    best_mismatch = max_mismatch + 1
    match_count = 0
    limit = len(haystack) - len(needle) + 1
    for i in range(limit):
        mismatches = 0
        for j, ch in enumerate(needle):
            if haystack[i + j] != ch:
                mismatches += 1
                if mismatches > max_mismatch:
                    break
        if mismatches <= max_mismatch:
            match_count += 1
            if mismatches < best_mismatch:
                best_mismatch = mismatches
                best_pos = i
    if best_pos is None:
        return None, None, 0
    return best_pos, best_mismatch, match_count


def get_content_length(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as resp:
        length = resp.headers.get("Content-Length")
    if length is None:
        raise RuntimeError("无法获取 Content-Length")
    return int(length)


def download_with_resume(url: str, dst: Path, expected_size: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    retry_5xx = 0
    retry_429 = 0

    while True:
        current_size = dst.stat().st_size if dst.exists() else 0
        if current_size >= expected_size:
            return

        headers = {}
        if current_size > 0:
            headers["Range"] = f"bytes={current_size}-"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp, dst.open("ab") as f:
                while True:
                    chunk = resp.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    current_size += len(chunk)
        except HTTPError as exc:
            if exc.code == 429 and retry_429 < 1:
                retry_429 += 1
                time.sleep(20)
                continue
            if 500 <= exc.code < 600 and retry_5xx < 1:
                retry_5xx += 1
                time.sleep(2)
                continue
            raise
        except URLError:
            if retry_5xx < 1:
                retry_5xx += 1
                time.sleep(2)
                continue
            raise

        # 连接正常结束但未完整下载，继续续传
        if current_size < expected_size:
            time.sleep(2)


def load_model(model_type: str, model_path: str, model_url: str, torch_home: Path):
    checkpoint_name = "RNA-FM_pretrained.pth"
    if model_type == "mrnafm":
        checkpoint_name = "file_mRNA-FM_pretrained.pth"

    checkpoint_path = torch_home / "hub" / "checkpoints" / checkpoint_name
    if model_path:
        path = Path(model_path)
    else:
        path = checkpoint_path
        expected_size = get_content_length(model_url)
        download_with_resume(model_url, path, expected_size)

    import fm

    if model_type == "mrnafm":
        return fm.pretrained.mrna_fm_t12(model_location=str(path))
    return fm.pretrained.rna_fm_t12(model_location=str(path))


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch_home = Path(args.torch_home)
    torch_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(torch_home))

    # 延迟导入，确保 TORCH_HOME 生效
    import fm

    df = pd.read_csv(args.input)
    if args.id_col not in df.columns:
        raise ValueError(f"缺少 id 列: {args.id_col}")

    seq_cols = [c.strip() for c in args.seq_cols.split(",") if c.strip()]
    for col in seq_cols:
        if col not in df.columns:
            raise ValueError(f"缺少序列列: {col}")

    if not seq_cols and not args.mrna_col:
        raise ValueError("未指定任何提取目标：请设置 --seq-cols 或 --mrna-col")

    rna_model = None
    rna_alphabet = None
    rna_max_seq_len = None
    rna_repr_layer = None
    rna_embed_dim = None

    # 仅在需要 siRNA 特征或 mRNA 使用 rnafm 时加载 RNA-FM，避免无谓下载与占用。
    need_rna_model = bool(seq_cols) or (bool(args.mrna_col) and args.mrna_model == "rnafm")
    if need_rna_model:
        rna_model, rna_alphabet = load_model(
            model_type="rnafm",
            model_path=args.model_path,
            model_url=args.model_url,
            torch_home=torch_home,
        )
        rna_max_positions = int(getattr(rna_model.args, "max_positions", 0))
        rna_max_seq_len = rna_max_positions
        if rna_alphabet.prepend_bos:
            rna_max_seq_len -= 1
        if rna_alphabet.append_eos:
            rna_max_seq_len -= 1

        rna_repr_layer = resolve_repr_layer(rna_model, args.repr_layer)
        rna_embed_dim = int(rna_model.args.embed_dim)

    input_stem = Path(args.input).name.rsplit(".", 1)[0]

    for col in seq_cols:
        if rna_model is None or rna_alphabet is None or rna_max_seq_len is None or rna_repr_layer is None or rna_embed_dim is None:
            raise RuntimeError("内部错误：siRNA 特征提取时 RNA-FM 模型未加载")
        out_path = output_dir / f"{input_stem}.{col}.rnafm.npz"
        meta_path = output_dir / f"{input_stem}.{col}.rnafm.meta.json"
        if out_path.exists() and not args.overwrite:
            raise FileExistsError(f"输出已存在: {out_path}")

        raw_seqs = df[col].tolist()
        cleaned_seqs: List[str | None] = []
        invalid_count = 0
        truncated_count = 0

        for s in raw_seqs:
            seq, invalid = clean_sequence(s)
            if seq is None:
                cleaned_seqs.append(None)
                continue
            if len(seq) > rna_max_seq_len:
                if args.long_seq_mode == "error":
                    raise ValueError(
                        f"序列超长({len(seq)}>{rna_max_seq_len})，列 {col}，请开启 truncate"
                    )
                seq = seq[:rna_max_seq_len]
                truncated_count += 1
            if invalid:
                invalid_count += 1
            cleaned_seqs.append(seq)

        unique_seqs = sorted({s for s in cleaned_seqs if s is not None})
        if unique_seqs:
            seq_embeddings = embed_sequences(
                model=rna_model,
                alphabet=rna_alphabet,
                sequences=unique_seqs,
                device=args.device,
                batch_size=args.batch_size,
                repr_layer=rna_repr_layer,
                pooling=args.pooling,
            )
        else:
            seq_embeddings = {}

        ids = df[args.id_col].to_numpy()
        embeddings = np.full((len(cleaned_seqs), rna_embed_dim), np.nan, dtype=np.float32)
        valid_count = 0
        for i, seq in enumerate(cleaned_seqs):
            if seq is None:
                continue
            embeddings[i] = seq_embeddings[seq].astype(np.float32, copy=False)
            valid_count += 1

        np.savez_compressed(
            out_path,
            ids=ids,
            embeddings=embeddings,
        )

        meta = {
            "input": str(args.input),
            "seq_col": col,
            "id_col": args.id_col,
            "pooling": args.pooling,
            "repr_layer": rna_repr_layer,
            "embed_dim": rna_embed_dim,
            "max_seq_len": rna_max_seq_len,
            "long_seq_mode": args.long_seq_mode,
            "rows": int(len(cleaned_seqs)),
            "valid_rows": int(valid_count),
            "missing_rows": int(len(cleaned_seqs) - valid_count),
            "invalid_replaced": int(invalid_count),
            "truncated": int(truncated_count),
            "output": str(out_path),
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    if args.mrna_col:
        if args.mrna_col not in df.columns:
            raise ValueError(f"缺少 mRNA 序列列: {args.mrna_col}")
        if args.align_sirna_col not in df.columns:
            raise ValueError(f"缺少对齐 siRNA 列: {args.align_sirna_col}")
        if args.align_fallback_col and args.align_fallback_col not in df.columns:
            raise ValueError(f"缺少对齐备选列: {args.align_fallback_col}")

        if args.mrna_model == "rnafm":
            if rna_model is None or rna_alphabet is None or rna_repr_layer is None or rna_embed_dim is None:
                raise RuntimeError("内部错误：mRNA 使用 rnafm 时 RNA-FM 模型未加载")
            mrna_model = rna_model
            mrna_alphabet = rna_alphabet
            mrna_repr_layer = rna_repr_layer
            mrna_embed_dim = rna_embed_dim
        else:
            mrna_model, mrna_alphabet = load_model(
                model_type="mrnafm",
                model_path=args.mrna_model_path,
                model_url=args.mrna_model_url,
                torch_home=torch_home,
            )
            mrna_repr_layer = resolve_repr_layer(mrna_model, args.repr_layer)
            mrna_embed_dim = int(mrna_model.args.embed_dim)

        mrna_max_positions = int(getattr(mrna_model.args, "max_positions", 0))
        mrna_max_seq_len = mrna_max_positions
        if mrna_alphabet.prepend_bos:
            mrna_max_seq_len -= 1
        if mrna_alphabet.append_eos:
            mrna_max_seq_len -= 1

        alignment_rows = []
        window_seqs: List[str | None] = []
        stats = {
            "mrna_missing": 0,
            "sirna_missing": 0,
            "align_not_found": 0,
            "align_mismatch_0": 0,
            "align_mismatch_1": 0,
            "align_source_antisense_rc": 0,
            "align_source_sense": 0,
            "window_truncated": 0,
            "window_kmer_trimmed": 0,
            "window_empty_after_trim": 0,
        }

        mrna_flank = int(args.mrna_window)
        max_mismatch = int(args.max_mismatch)

        for row in df.itertuples(index=False):
            row_dict = row._asdict()
            row_id = row_dict.get(args.id_col)
            mrna_raw = row_dict.get(args.mrna_col)
            sirna_raw = row_dict.get(args.align_sirna_col)
            fallback_raw = row_dict.get(args.align_fallback_col) if args.align_fallback_col else None

            mrna_seq, _ = clean_sequence(mrna_raw)
            if mrna_seq is None:
                stats["mrna_missing"] += 1
                window_seqs.append(None)
                alignment_rows.append(
                    {
                        "id": row_id,
                        "match_found": 0,
                        "match_pos": "",
                        "match_mismatch": "",
                        "match_source": "",
                        "match_count": 0,
                        "target_len": "",
                        "window_start": "",
                        "window_end": "",
                    }
                )
                continue

            sirna_seq, _ = clean_sequence(sirna_raw)
            fallback_seq, _ = clean_sequence(fallback_raw) if fallback_raw is not None else (None, False)
            if sirna_seq is None and fallback_seq is None:
                stats["sirna_missing"] += 1
                window_seqs.append(None)
                alignment_rows.append(
                    {
                        "id": row_id,
                        "match_found": 0,
                        "match_pos": "",
                        "match_mismatch": "",
                        "match_source": "",
                        "match_count": 0,
                        "target_len": "",
                        "window_start": "",
                        "window_end": "",
                    }
                )
                continue

            candidates = []
            if sirna_seq is not None:
                candidates.append(("antisense_rc", reverse_complement_rna(sirna_seq)))
            if fallback_seq is not None:
                candidates.append(("sense", fallback_seq))

            best = None
            for source, target_seq in candidates:
                pos, mism, count = find_best_match(mrna_seq, target_seq, max_mismatch)
                if pos is None:
                    continue
                if best is None or mism < best["mismatch"]:
                    best = {
                        "source": source,
                        "pos": pos,
                        "mismatch": mism,
                        "count": count,
                        "target_len": len(target_seq),
                    }

            if best is None:
                stats["align_not_found"] += 1
                window_seqs.append(None)
                alignment_rows.append(
                    {
                        "id": row_id,
                        "match_found": 0,
                        "match_pos": "",
                        "match_mismatch": "",
                        "match_source": "",
                        "match_count": 0,
                        "target_len": "",
                        "window_start": "",
                        "window_end": "",
                    }
                )
                continue

            if best["mismatch"] == 0:
                stats["align_mismatch_0"] += 1
            elif best["mismatch"] == 1:
                stats["align_mismatch_1"] += 1

            if best["source"] == "antisense_rc":
                stats["align_source_antisense_rc"] += 1
            else:
                stats["align_source_sense"] += 1

            target_len = best["target_len"]
            window_start = max(0, best["pos"] - mrna_flank)
            window_end = min(len(mrna_seq), best["pos"] + target_len + mrna_flank)
            window_seq = mrna_seq[window_start:window_end]

            if len(window_seq) > mrna_max_seq_len:
                if args.long_seq_mode == "error":
                    raise ValueError(
                        f"mRNA 窗口超长({len(window_seq)}>{mrna_max_seq_len})，请减小窗口或开启 truncate"
                    )
                window_seq = window_seq[:mrna_max_seq_len]
                stats["window_truncated"] += 1

            if mrna_alphabet.k_mer > 1:
                trim_len = len(window_seq) % mrna_alphabet.k_mer
                if trim_len:
                    window_seq = window_seq[: len(window_seq) - trim_len]
                    stats["window_kmer_trimmed"] += 1

            if not window_seq:
                stats["window_empty_after_trim"] += 1
                window_seqs.append(None)
                alignment_rows.append(
                    {
                        "id": row_id,
                        "match_found": 1,
                        "match_pos": best["pos"],
                        "match_mismatch": best["mismatch"],
                        "match_source": best["source"],
                        "match_count": best["count"],
                        "target_len": target_len,
                        "window_start": window_start,
                        "window_end": window_end,
                    }
                )
                continue

            window_seqs.append(window_seq)
            alignment_rows.append(
                {
                    "id": row_id,
                    "match_found": 1,
                    "match_pos": best["pos"],
                    "match_mismatch": best["mismatch"],
                    "match_source": best["source"],
                    "match_count": best["count"],
                    "target_len": target_len,
                    "window_start": window_start,
                    "window_end": window_end,
                }
            )

        window_unique = sorted({s for s in window_seqs if s is not None})
        if window_unique:
            window_embeddings = embed_sequences(
                model=mrna_model,
                alphabet=mrna_alphabet,
                sequences=window_unique,
                device=args.device,
                batch_size=args.batch_size,
                repr_layer=mrna_repr_layer,
                pooling=args.pooling,
            )
        else:
            window_embeddings = {}

        ids = df[args.id_col].to_numpy()
        mrna_embeddings = np.full((len(window_seqs), mrna_embed_dim), np.nan, dtype=np.float32)
        mrna_valid = 0
        for i, seq in enumerate(window_seqs):
            if seq is None:
                continue
            mrna_embeddings[i] = window_embeddings[seq].astype(np.float32, copy=False)
            mrna_valid += 1

        model_tag = args.mrna_model
        mrna_out_path = output_dir / f"{input_stem}.mrna_window_{mrna_flank}.{model_tag}.npz"
        mrna_meta_path = output_dir / f"{input_stem}.mrna_window_{mrna_flank}.{model_tag}.meta.json"
        mrna_align_path = output_dir / f"{input_stem}.mrna_window_{mrna_flank}.alignment.csv"
        if mrna_out_path.exists() and not args.overwrite:
            raise FileExistsError(f"输出已存在: {mrna_out_path}")

        np.savez_compressed(
            mrna_out_path,
            ids=ids,
            embeddings=mrna_embeddings,
        )

        align_df = pd.DataFrame(alignment_rows)
        align_df.to_csv(mrna_align_path, index=False)

        mrna_meta = {
            "input": str(args.input),
            "mrna_col": args.mrna_col,
            "align_sirna_col": args.align_sirna_col,
            "align_fallback_col": args.align_fallback_col,
            "max_mismatch": max_mismatch,
            "mrna_window": mrna_flank,
            "model": model_tag,
            "pooling": args.pooling,
            "repr_layer": mrna_repr_layer,
            "embed_dim": mrna_embed_dim,
            "max_seq_len": mrna_max_seq_len,
            "rows": int(len(window_seqs)),
            "valid_rows": int(mrna_valid),
            "missing_rows": int(len(window_seqs) - mrna_valid),
            "stats": stats,
            "alignment_output": str(mrna_align_path),
            "output": str(mrna_out_path),
        }
        with mrna_meta_path.open("w", encoding="utf-8") as f:
            json.dump(mrna_meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
