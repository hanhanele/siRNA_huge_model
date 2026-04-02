#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import torch


ALLOWED_TOKENS = set("ACGURYKMSWBDHVN-X")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract chunked pooled RNA-FM features for full transcripts")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seq-col", default="transcript_seq")
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repr-layer", default="last")
    parser.add_argument("--rnafm-root", default="/data/design/siRNA/OligoFormer/RNA-FM")
    parser.add_argument("--model-path", default="/data/design/siRNA/OligoFormer/RNA-FM/redevelop/pretrained/RNA-FM_pretrained.pth")
    parser.add_argument("--chunk-len", type=int, default=960)
    parser.add_argument("--chunk-stride", type=int, default=720)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    return parser.parse_args()


def clean_sequence(raw: object) -> str | None:
    if raw is None or pd.isna(raw):
        return None
    text = str(raw).strip()
    if not text:
        return None
    text = text.upper().replace("T", "U")
    cleaned = []
    for ch in text:
        cleaned.append(ch if ch in ALLOWED_TOKENS else "N")
    out = "".join(cleaned)
    return out or None


def resolve_repr_layer(model, repr_layer: str) -> int:
    if repr_layer == "last":
        return int(model.num_layers)
    return int(repr_layer)


def pool_token128(rep: torch.Tensor) -> np.ndarray:
    usable = (int(rep.shape[-1]) // 5) * 5
    rep = rep[:, :usable]
    token128 = rep.view(rep.shape[0], usable // 5, 5).mean(dim=2)
    return token128.mean(dim=0).cpu().numpy()


def chunk_starts(seq_len: int, chunk_len: int, stride: int) -> List[int]:
    if seq_len <= chunk_len:
        return [0]
    starts = list(range(0, max(seq_len - chunk_len, 0) + 1, max(1, stride)))
    last = seq_len - chunk_len
    if starts[-1] != last:
        starts.append(last)
    return starts


def chunk_sequence(seq: str, chunk_len: int, stride: int) -> List[str]:
    return [seq[start : start + chunk_len] for start in chunk_starts(len(seq), chunk_len, stride)]


def embed_chunks(
    model,
    alphabet,
    chunks: Iterable[str],
    device: str,
    batch_size: int,
    repr_layer: int,
) -> List[np.ndarray]:
    batch_converter = alphabet.get_batch_converter()
    chunk_list = list(chunks)
    outputs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(chunk_list), batch_size):
            batch = chunk_list[start : start + batch_size]
            _, _, tokens = batch_converter([(str(i), seq) for i, seq in enumerate(batch)])
            tokens = tokens.to(device)
            out = model(tokens, repr_layers=[repr_layer], return_contacts=False)
            reps = out["representations"][repr_layer].cpu()
            token_lens = (tokens != alphabet.padding_idx).sum(1).cpu().tolist()
            for i, seq in enumerate(batch):
                seq_len = token_lens[i]
                start_idx = 1 if alphabet.prepend_bos else 0
                end_idx = seq_len - 1 if alphabet.append_eos else seq_len
                token_rep = reps[i, start_idx:end_idx]
                outputs.append(pool_token128(token_rep))
    return outputs


def embed_unique_sequences(
    model,
    alphabet,
    sequences: List[str],
    device: str,
    batch_size: int,
    repr_layer: int,
    chunk_len: int,
    chunk_stride: int,
) -> Dict[str, np.ndarray]:
    model.eval()
    model.to(device)
    outputs: Dict[str, np.ndarray] = {}
    for seq in sequences:
        chunks = chunk_sequence(seq, chunk_len=chunk_len, stride=chunk_stride)
        pooled_chunks = embed_chunks(
            model=model,
            alphabet=alphabet,
            chunks=chunks,
            device=device,
            batch_size=batch_size,
            repr_layer=repr_layer,
        )
        weights = np.asarray([len(chunk) for chunk in chunks], dtype=np.float32)
        stacked = np.stack(pooled_chunks, axis=0).astype(np.float32, copy=False)
        outputs[seq] = (stacked * weights[:, None]).sum(axis=0) / np.clip(weights.sum(), 1.0, None)
    return outputs


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rnafm_root = Path(args.rnafm_root)
    if str(rnafm_root) not in sys.path:
        sys.path.insert(0, str(rnafm_root))
    import fm

    df = pd.read_csv(args.input)
    if args.id_col not in df.columns:
        raise ValueError(f"missing id col: {args.id_col}")
    if args.seq_col not in df.columns:
        raise ValueError(f"missing seq col: {args.seq_col}")

    model, alphabet = fm.pretrained.rna_fm_t12(model_location=str(args.model_path))
    repr_layer = resolve_repr_layer(model, args.repr_layer)
    embed_dim = int(model.args.embed_dim // 5)
    out_dtype = np.float16 if args.dtype == "float16" else np.float32

    seqs = [clean_sequence(x) for x in df[args.seq_col].tolist()]
    unique_seqs = sorted({s for s in seqs if s is not None})
    seq_to_emb = embed_unique_sequences(
        model=model,
        alphabet=alphabet,
        sequences=unique_seqs,
        device=args.device,
        batch_size=args.batch_size,
        repr_layer=repr_layer,
        chunk_len=args.chunk_len,
        chunk_stride=args.chunk_stride,
    )

    embeddings = np.full((len(df), embed_dim), np.nan, dtype=out_dtype)
    valid = 0
    for i, seq in enumerate(seqs):
        if seq is None:
            continue
        embeddings[i] = seq_to_emb[seq].astype(out_dtype, copy=False)
        valid += 1

    input_stem = Path(args.input).name.rsplit(".", 1)[0]
    out_path = output_dir / f"{input_stem}.{args.seq_col}.rnafm_transcript_pooled.npz"
    meta_path = output_dir / f"{input_stem}.{args.seq_col}.rnafm_transcript_pooled.meta.json"
    np.savez_compressed(out_path, ids=df[args.id_col].to_numpy(), embeddings=embeddings)
    meta = {
        "input": str(args.input),
        "seq_col": args.seq_col,
        "rows": int(len(df)),
        "valid_rows": int(valid),
        "embed_dim": int(embed_dim),
        "repr_layer": int(repr_layer),
        "chunk_len": int(args.chunk_len),
        "chunk_stride": int(args.chunk_stride),
        "pooling": "chunked_weighted_mean_token128",
        "model_path": str(args.model_path),
        "output": str(out_path),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote {out_path} valid={valid}/{len(df)}")


if __name__ == "__main__":
    main()
