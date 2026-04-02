#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch


ALLOWED_TOKENS = set("ACGURYKMSWBDHVN-X")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract token-level RNA-FM features compressed to 128 channels")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seq-cols", default="guide_seq,target_window")
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repr-layer", default="last")
    parser.add_argument("--rnafm-root", default="/data/design/siRNA/OligoFormer/RNA-FM")
    parser.add_argument("--model-path", default="/data/design/siRNA/OligoFormer/RNA-FM/redevelop/pretrained/RNA-FM_pretrained.pth")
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
    return "".join(cleaned)


def resolve_repr_layer(model, repr_layer: str) -> int:
    if repr_layer == "last":
        return int(model.num_layers)
    return int(repr_layer)


def oligoformer_token128(rep: torch.Tensor) -> np.ndarray:
    # rep: [seq_len, embed_dim]
    seq_len, embed_dim = rep.shape
    usable = (embed_dim // 5) * 5
    rep = rep[:, :usable]
    token128 = rep.view(seq_len, usable // 5, 5).mean(dim=2)
    return token128.cpu().numpy()


def embed_unique_sequences(
    model,
    alphabet,
    sequences: List[str],
    device: str,
    batch_size: int,
    repr_layer: int,
) -> Dict[str, np.ndarray]:
    batch_converter = alphabet.get_batch_converter()
    model.eval()
    model.to(device)
    outputs: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            _, _, tokens = batch_converter([(str(i), s) for i, s in enumerate(batch)])
            tokens = tokens.to(device)
            out = model(tokens, repr_layers=[repr_layer], return_contacts=False)
            reps = out["representations"][repr_layer].cpu()
            token_lens = (tokens != alphabet.padding_idx).sum(1).cpu().tolist()
            for i, seq in enumerate(batch):
                seq_len = token_lens[i]
                start_idx = 1 if alphabet.prepend_bos else 0
                end_idx = seq_len - 1 if alphabet.append_eos else seq_len
                token_rep = reps[i, start_idx:end_idx]
                outputs[seq] = oligoformer_token128(token_rep)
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

    model, alphabet = fm.pretrained.rna_fm_t12(model_location=str(args.model_path))
    repr_layer = resolve_repr_layer(model, args.repr_layer)
    embed_dim = int(model.args.embed_dim // 5)
    out_dtype = np.float16 if args.dtype == "float16" else np.float32

    input_stem = Path(args.input).name.rsplit(".", 1)[0]
    seq_cols = [c.strip() for c in args.seq_cols.split(",") if c.strip()]
    for col in seq_cols:
        if col not in df.columns:
            raise ValueError(f"missing sequence col: {col}")
        seqs = [clean_sequence(x) for x in df[col].tolist()]
        unique_seqs = sorted({s for s in seqs if s is not None})
        seq_to_emb = embed_unique_sequences(
            model=model,
            alphabet=alphabet,
            sequences=unique_seqs,
            device=args.device,
            batch_size=args.batch_size,
            repr_layer=repr_layer,
        )
        max_len = int(max((len(s) for s in seqs if s is not None), default=0))
        embeddings = np.zeros((len(df), max_len, embed_dim), dtype=out_dtype)
        lengths = np.zeros(len(df), dtype=np.int16)
        valid = 0
        for i, seq in enumerate(seqs):
            if seq is None:
                continue
            token128 = seq_to_emb[seq].astype(out_dtype, copy=False)
            cur_len = int(token128.shape[0])
            embeddings[i, :cur_len] = token128
            lengths[i] = cur_len
            valid += 1

        out_path = output_dir / f"{input_stem}.{col}.rnafm_token128.npz"
        meta_path = output_dir / f"{input_stem}.{col}.rnafm_token128.meta.json"
        np.savez_compressed(out_path, ids=df[args.id_col].to_numpy(), embeddings=embeddings, lengths=lengths)
        meta = {
            "input": str(args.input),
            "seq_col": col,
            "rows": int(len(df)),
            "valid_rows": int(valid),
            "embed_dim": int(embed_dim),
            "max_len": int(max_len),
            "repr_layer": int(repr_layer),
            "pooling": "mean_over_channel_groups_of_5_keep_tokens",
            "model_path": str(args.model_path),
            "output": str(out_path),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ok] wrote {out_path} valid={valid}/{len(df)}")


if __name__ == "__main__":
    main()
