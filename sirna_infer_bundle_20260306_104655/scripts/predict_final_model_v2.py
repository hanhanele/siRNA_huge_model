#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""使用已训练好的 v2 纯序列模型做离线预测（不再训练）。

输入：
1) 新样本 CSV（至少包含 id、siRNA 正反义链与条件列）
2) 与该 CSV 对应的三路特征 npz（sense/antisense/mRNA）
3) 已训练模型目录（包含 r*_f*.best.pt 与 metrics.json）

输出：
- predictions.csv（id,y_pred）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from train_sequence_model_v2 import (
    CONDITION_COLS,
    GatedFusionRegressor,
    NormStats,
    SplitRaw,
    apply_norm,
    build_condition_features,
    build_thermo_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="v2 纯序列模型离线预测")
    parser.add_argument("--input-csv", required=True, help="待预测样本 CSV")
    parser.add_argument("--feature-dir", required=True, help="特征目录（npz）")
    parser.add_argument("--model-dir", required=True, help="模型目录（含 metrics.json 与 r*_f*.best.pt）")
    parser.add_argument("--output-csv", required=True, help="预测输出 CSV（id,y_pred）")

    parser.add_argument("--id-col", default="id", help="样本 ID 列名")
    parser.add_argument("--sense-col", default="siRNA_sense_seq", help="正义链列名")
    parser.add_argument("--antisense-col", default="siRNA_antisense_seq", help="反义链列名")

    parser.add_argument("--sense-suffix", default="siRNA_sense_seq.rnafm", help="sense 特征后缀")
    parser.add_argument("--antisense-suffix", default="siRNA_antisense_seq.rnafm", help="antisense 特征后缀")
    parser.add_argument("--mrna-suffix", default="mrna_window_100.mrnafm", help="mRNA 特征后缀")

    parser.add_argument("--device", default="cuda", help="推理设备：cuda/cpu")
    parser.add_argument("--batch-size", type=int, default=512, help="推理批大小")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers，默认 0 避免权限问题")

    parser.add_argument("--target-min", type=float, default=0.0, help="预测下界")
    parser.add_argument("--target-max", type=float, default=100.0, help="预测上界")
    parser.add_argument("--disable-target-clip", action="store_true", help="关闭预测裁剪")
    return parser.parse_args()


def _read_input_df(args: argparse.Namespace) -> pd.DataFrame:
    need_cols = [
        args.id_col,
        args.sense_col,
        args.antisense_col,
    ] + CONDITION_COLS
    df = pd.read_csv(args.input_csv)
    miss = [c for c in need_cols if c not in df.columns]
    if miss:
        raise ValueError(f"输入 CSV 缺少列: {miss}")
    if df[args.id_col].duplicated().any():
        raise ValueError(f"输入 CSV 的 {args.id_col} 存在重复值")
    return df[need_cols].copy()


def _load_npz(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"缺少特征文件: {path}")
    with np.load(path, allow_pickle=True) as d:
        ids = d["ids"]
        if ids.dtype == object:
            ids = ids.astype(str)
        emb = d["embeddings"].astype(np.float32, copy=False)
    return ids, emb


def _align_feature_by_id(ids_ref: np.ndarray, ids_feat: np.ndarray, emb: np.ndarray, name: str) -> np.ndarray:
    if len(ids_ref) == len(ids_feat) and np.array_equal(ids_ref, ids_feat):
        return emb
    mapper: Dict[object, int] = {k: i for i, k in enumerate(ids_feat.tolist())}
    out = np.empty((len(ids_ref), emb.shape[1]), dtype=np.float32)
    miss = 0
    for i, k in enumerate(ids_ref):
        idx = mapper.get(k)
        if idx is None:
            out[i] = np.nan
            miss += 1
        else:
            out[i] = emb[idx]
    if miss > 0:
        raise ValueError(f"{name} 特征按 id 对齐失败，缺失 {miss} 行")
    return out


def _predict_one_model(
    model: GatedFusionRegressor,
    ckpt: Dict[str, object],
    sense: np.ndarray,
    antisense: np.ndarray,
    mrna: np.ndarray,
    thermo: np.ndarray,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    do_clip: bool,
    target_min: float,
    target_max: float,
) -> np.ndarray:
    norm = NormStats(
        emb_mean=np.asarray(ckpt["norm"]["emb_mean"], dtype=np.float32),
        emb_std=np.asarray(ckpt["norm"]["emb_std"], dtype=np.float32),
        thermo_mean=np.asarray(ckpt["norm"]["thermo_mean"], dtype=np.float32),
        thermo_std=np.asarray(ckpt["norm"]["thermo_std"], dtype=np.float32),
    )
    s, a, m, t, mm = apply_norm(sense, antisense, mrna, thermo, norm)
    zeros = np.zeros((len(s),), dtype=np.float32)

    ds = TensorDataset(
        torch.from_numpy(s),
        torch.from_numpy(a),
        torch.from_numpy(m),
        torch.from_numpy(t),
        torch.from_numpy(mm),
        torch.from_numpy(zeros),
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model.eval()
    out = []
    with torch.no_grad():
        for bs, ba, bm, bt, bmm, _ in loader:
            bs = bs.to(device)
            ba = ba.to(device)
            bm = bm.to(device)
            bt = bt.to(device)
            bmm = bmm.to(device)
            pred_n = model(bs, ba, bm, bt, bmm).detach().cpu().numpy()
            out.append(pred_n)
    pred_n = np.concatenate(out, axis=0)

    y_mean = float(ckpt["y_mean"])
    y_std = float(ckpt["y_std"])
    pred = pred_n * y_std + y_mean
    if do_clip:
        pred = np.clip(pred, target_min, target_max)
    return pred.astype(np.float32, copy=False)


def main() -> None:
    args = parse_args()

    model_dir = Path(args.model_dir)
    feature_dir = Path(args.feature_dir)
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    metrics_path = model_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"缺少 metrics.json: {metrics_path}")
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    cfg = metrics.get("config", {})

    ckpt_paths = sorted(model_dir.glob("r*_f*.best.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"模型目录下未找到 r*_f*.best.pt: {model_dir}")

    # 模型目标裁剪策略：优先命令行；否则沿用训练配置。
    train_target_clip = bool(cfg.get("target_clip", True))
    do_clip = (not args.disable_target_clip) and train_target_clip

    df = _read_input_df(args)
    ids = df[args.id_col].to_numpy()
    input_stem = Path(args.input_csv).name.rsplit(".", 1)[0]

    sense_ids, sense_emb = _load_npz(feature_dir / f"{input_stem}.{args.sense_suffix}.npz")
    anti_ids, anti_emb = _load_npz(feature_dir / f"{input_stem}.{args.antisense_suffix}.npz")
    mrna_ids, mrna_emb = _load_npz(feature_dir / f"{input_stem}.{args.mrna_suffix}.npz")

    sense = _align_feature_by_id(ids, sense_ids, sense_emb, "sense")
    antisense = _align_feature_by_id(ids, anti_ids, anti_emb, "antisense")
    mrna = _align_feature_by_id(ids, mrna_ids, mrna_emb, "mrna")

    tmp_raw = SplitRaw(
        ids=ids,
        target=np.zeros((len(ids),), dtype=np.float32),
        sense_seq=df[args.sense_col].astype(str).tolist(),
        antisense_seq=df[args.antisense_col].astype(str).tolist(),
        sense_emb=sense,
        antisense_emb=antisense,
        mrna_emb=mrna,
        concentration=df["siRNA_concentration"].to_numpy(dtype=np.float32),
        duration_h=df["Duration_after_transfection_h"].to_numpy(dtype=np.float32),
        transfection_method=df["Transfection_method"].fillna("").astype(str).tolist(),
        cell_line=df["cell_line_donor"].fillna("").astype(str).tolist(),
        species=df["gene_target_species"].fillna("").astype(str).tolist(),
    )
    thermo = np.concatenate(
        [
            build_thermo_features(tmp_raw.sense_seq, tmp_raw.antisense_seq),
            build_condition_features(tmp_raw),
        ],
        axis=1,
    ).astype(np.float32, copy=False)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] cuda 不可用，自动回退 cpu")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    model_kwargs = {
        "sense_dim": int(sense.shape[1]),
        "antisense_dim": int(antisense.shape[1]),
        "mrna_dim": int(mrna.shape[1]),
        "d_model": int(cfg.get("d_model", 256)),
        "n_heads": int(cfg.get("n_heads", 8)),
        "n_layers": int(cfg.get("n_layers", 3)),
        "ff_mult": int(cfg.get("ff_mult", 4)),
        "dropout": float(cfg.get("dropout", 0.1)),
        "thermo_dim": int(thermo.shape[1]),
        "thermo_hidden": int(cfg.get("thermo_hidden", 128)),
        "se_hidden": int(cfg.get("se_hidden", 128)),
        "head_hidden_mult": int(cfg.get("head_hidden_mult", 3)),
    }

    pred_sum = np.zeros((len(ids),), dtype=np.float32)
    for i, ckpt_path in enumerate(ckpt_paths, start=1):
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location=device)

        model = GatedFusionRegressor(**model_kwargs).to(device)
        model.load_state_dict(ckpt["model_state"])
        pred = _predict_one_model(
            model=model,
            ckpt=ckpt,
            sense=sense,
            antisense=antisense,
            mrna=mrna,
            thermo=thermo,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            do_clip=do_clip,
            target_min=args.target_min,
            target_max=args.target_max,
        )
        pred_sum += pred
        print(f"[{i}/{len(ckpt_paths)}] done: {ckpt_path.name}")

    pred_mean = pred_sum / float(len(ckpt_paths))
    out_df = pd.DataFrame({args.id_col: ids, "y_pred": pred_mean})
    out_df.to_csv(out_csv, index=False)

    print(f"样本数: {len(out_df)}")
    print(f"模型数: {len(ckpt_paths)}")
    print(f"输出: {out_csv}")


if __name__ == "__main__":
    main()
