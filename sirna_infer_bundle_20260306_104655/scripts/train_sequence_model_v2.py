#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 纯序列模型（优化版）：
- 三路 embedding 交互 Transformer
- 热力学特征分支
- 目标标准化 + Huber/相关性复合损失
- EMA + Warmup/Cosine 调度
- Repeated KFold 集成

约束：不读取、不使用任何修饰信息列。
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DATASET_STEM = "siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean"

# 简化版 RNA 配对能量表（相对值，用于构造热力学先验特征）
DINUC_STABILITY = {
    "AA": -0.9,
    "AU": -1.1,
    "UA": -1.3,
    "CA": -1.8,
    "AC": -1.8,
    "CU": -2.1,
    "UC": -2.1,
    "GA": -2.0,
    "AG": -2.0,
    "GU": -1.3,
    "UG": -1.3,
    "CG": -2.4,
    "GC": -3.4,
    "GG": -2.5,
    "CC": -2.5,
    "UU": -0.9,
}

CONDITION_COLS = [
    "siRNA_concentration",
    "Duration_after_transfection_h",
    "Transfection_method",
    "cell_line_donor",
    "gene_target_species",
]

CELL_LINE_VOCAB = [
    "A549 Cells",
    "BE(2)-C Cells",
    "COS-7 Cells",
    "Hep3B Cells",
    "Hepa1-6 Cells",
    "HepG2 Cells",
    "Neuro2a Cells",
    "Primary Human Hepatocytes",
    "Primary Monkey Hepatocytes",
    "Primary Mouse Hepatocytes",
]

SPECIES_VOCAB = [
    "Homo sapiens",
    "Macaca fascicularis",
    "Mus musculus",
]


@dataclass
class SplitRaw:
    ids: np.ndarray
    target: np.ndarray
    sense_seq: List[str]
    antisense_seq: List[str]
    sense_emb: np.ndarray
    antisense_emb: np.ndarray
    mrna_emb: np.ndarray
    concentration: np.ndarray
    duration_h: np.ndarray
    transfection_method: List[str]
    cell_line: List[str]
    species: List[str]


@dataclass
class NormStats:
    emb_mean: np.ndarray
    emb_std: np.ndarray
    thermo_mean: np.ndarray
    thermo_std: np.ndarray


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.ema_model = deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_params = dict(self.ema_model.named_parameters())
        model_params = dict(model.named_parameters())
        for k in ema_params.keys():
            ema_params[k].mul_(self.decay).add_(model_params[k].detach(), alpha=1.0 - self.decay)

        ema_buffers = dict(self.ema_model.named_buffers())
        model_buffers = dict(model.named_buffers())
        for k in ema_buffers.keys():
            ema_buffers[k].copy_(model_buffers[k])


class GatedInteractionLayer(nn.Module):
    """门控双线性交互层：sense↔antisense, sense↔mRNA, antisense↔mRNA。

    每对向量通过学习的门控信号调制元素积交互，随后用残差更新原始表示。
    """

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.gate_sa = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.gate_sm = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.gate_am = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())

        self.update_s = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout),
        )
        self.update_a = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout),
        )
        self.update_m = nn.Sequential(
            nn.Linear(d_model * 3, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout),
        )

    def forward(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        m: torch.Tensor,
        mrna_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sa = self.gate_sa(torch.cat([s, a], -1)) * s * a
        sm = self.gate_sm(torch.cat([s, m], -1)) * s * m * mrna_mask
        am = self.gate_am(torch.cat([a, m], -1)) * a * m * mrna_mask

        s = s + self.update_s(torch.cat([s, sa, sm], -1))
        a = a + self.update_a(torch.cat([a, sa, am], -1))
        m = m + self.update_m(torch.cat([m, sm, am], -1))
        return s, a, m


class GatedFusionRegressor(nn.Module):
    """门控交互融合回归模型。

    - 投影 + LayerNorm 将三路 embedding 映射到统一空间
    - 多层 GatedInteractionLayer 做显式成对门控交互 + 残差更新
    - SE（Squeeze-Excitation）注意力加权 6 路特征
    - 门控热力学/条件分支
    - LayerNorm + MLP 预测头
    """

    def __init__(
        self,
        sense_dim: int,
        antisense_dim: int,
        mrna_dim: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        ff_mult: int,
        dropout: float,
        thermo_dim: int,
        thermo_hidden: int,
        se_hidden: int,
        head_hidden_mult: int,
    ) -> None:
        super().__init__()

        self.sense_proj = nn.Sequential(nn.Linear(sense_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.antisense_proj = nn.Sequential(nn.Linear(antisense_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.mrna_proj = nn.Sequential(nn.Linear(mrna_dim, d_model), nn.LayerNorm(d_model), nn.GELU())

        self.layers = nn.ModuleList([GatedInteractionLayer(d_model, dropout) for _ in range(n_layers)])

        se_hidden = max(16, int(se_hidden))
        head_hidden_mult = max(1, int(head_hidden_mult))
        head_hidden = d_model * head_hidden_mult

        self.se = nn.Sequential(nn.Linear(6 * d_model, se_hidden), nn.ReLU(), nn.Linear(se_hidden, 6), nn.Sigmoid())

        self.thermo_net = nn.Sequential(
            nn.Linear(thermo_dim, thermo_hidden),
            nn.LayerNorm(thermo_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(thermo_hidden, thermo_hidden),
            nn.GELU(),
        )
        self.thermo_gate = nn.Sequential(nn.Linear(thermo_dim, thermo_hidden), nn.Sigmoid())

        fusion_dim = 6 * d_model + thermo_hidden
        self.head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        sense: torch.Tensor,
        antisense: torch.Tensor,
        mrna: torch.Tensor,
        thermo: torch.Tensor,
        mrna_missing: torch.Tensor,
    ) -> torch.Tensor:
        s = self.sense_proj(sense)
        a = self.antisense_proj(antisense)
        m = self.mrna_proj(mrna)

        mrna_mask = 1.0 - mrna_missing
        m = m * mrna_mask

        for layer in self.layers:
            s, a, m = layer(s, a, m, mrna_mask)

        sa, sm, am = s * a, s * m, a * m
        concat = torch.cat([s, a, m, sa, sm, am], dim=-1)
        se_w = self.se(concat)
        weighted = torch.cat([v * se_w[:, i : i + 1] for i, v in enumerate([s, a, m, sa, sm, am])], dim=-1)

        thermo_out = self.thermo_net(thermo) * self.thermo_gate(thermo)

        return self.head(torch.cat([weighted, thermo_out], dim=-1)).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="v2 纯序列 siRNA 回归模型训练（优化版，不含修饰信息）")
    parser.add_argument("--data-dir", default="data/splits", help="数据切分 CSV 目录")
    parser.add_argument("--feature-dir", default="data/features/rnafm", help="特征 npz 目录")
    parser.add_argument("--dataset-stem", default=DATASET_STEM, help="数据文件前缀")
    parser.add_argument("--id-col", default="id", help="样本 ID 列名")
    parser.add_argument("--target-col", default="mRNA_remaining_pct", help="目标列名")

    parser.add_argument("--batch-size", type=int, default=256, help="批大小")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--device", default="cuda", help="设备")
    parser.add_argument("--epochs", type=int, default=100, help="最大 epoch")
    parser.add_argument("--patience", type=int, default=14, help="早停容忍")
    parser.add_argument("--lr", type=float, default=7e-4, help="初始学习率")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="余弦调度最小学习率比例")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="warmup epoch")
    parser.add_argument("--weight-decay", type=float, default=2e-4, help="权重衰减")
    parser.add_argument("--dropout", type=float, default=0.15, help="dropout")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--k-folds", type=int, default=5, help="KFold 数")
    parser.add_argument("--repeats", type=int, default=1, help="重复 KFold 次数")

    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA 衰减")
    parser.add_argument("--corr-loss-weight", type=float, default=0.15, help="相关性损失权重")
    parser.add_argument("--use-amp", action="store_true", help="启用混合精度（仅 cuda）")

    parser.add_argument("--target-min", type=float, default=0.0, help="预测下界")
    parser.add_argument("--target-max", type=float, default=100.0, help="预测上界")
    parser.add_argument("--disable-target-clip", action="store_true", help="关闭预测裁剪")

    parser.add_argument("--d-model", type=int, default=320, help="Transformer hidden")
    parser.add_argument("--n-heads", type=int, default=8, help="注意力头数")
    parser.add_argument("--n-layers", type=int, default=4, help="Transformer 层数")
    parser.add_argument("--ff-mult", type=int, default=4, help="FFN 扩展倍数")
    parser.add_argument("--thermo-hidden", type=int, default=192, help="热力学分支隐藏维度")
    parser.add_argument("--se-hidden", type=int, default=128, help="SE 模块隐藏维度")
    parser.add_argument("--head-hidden-mult", type=int, default=3, help="预测头隐藏层倍率（相对 d_model）")

    parser.add_argument("--mixup-alpha", type=float, default=0.0, help="Mixup alpha（默认关闭；siRNA 任务推荐 0）")
    parser.add_argument(
        "--selection-metric",
        type=str,
        default="spearman",
        choices=["spearman", "rmse"],
        help="早停与最佳模型选择指标",
    )
    parser.add_argument("--selection-min-delta", type=float, default=1e-4, help="判定改进所需最小提升")

    parser.add_argument("--output-dir", default="outputs/sequence_model_v2", help="输出目录")
    parser.add_argument("--exp-tag", default="", help="实验标签（用于追踪对比）")
    parser.add_argument("--save-fold-preds", action="store_true", help="保存每折预测文件")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_rna_sequence(raw: str | None) -> str:
    if raw is None:
        return ""
    s = str(raw).upper().replace("T", "U")
    s = "".join(ch for ch in s if ch in {"A", "C", "G", "U"})
    return s


def seq_gc_fraction(seq: str) -> float:
    if not seq:
        return 0.0
    gc = sum(ch in {"G", "C"} for ch in seq)
    return gc / len(seq)


def seq_au_fraction(seq: str) -> float:
    if not seq:
        return 0.0
    au = sum(ch in {"A", "U"} for ch in seq)
    return au / len(seq)


def dinuc_stability_score(seq: str) -> float:
    if len(seq) < 2:
        return 0.0
    vals = [DINUC_STABILITY.get(seq[i : i + 2], -1.5) for i in range(len(seq) - 1)]
    return float(np.mean(vals))


def terminal_bias(seq: str) -> Tuple[float, float]:
    if len(seq) == 0:
        return 0.0, 0.0
    left = 1.0 if seq[0] in {"A", "U"} else 0.0
    right = 1.0 if seq[-1] in {"A", "U"} else 0.0
    return left, right


def seed_gc(seq: str, start: int, end: int) -> float:
    if len(seq) < end:
        return 0.0
    sub = seq[start:end]
    return seq_gc_fraction(sub)


def build_thermo_features(sense_seq: List[str], antisense_seq: List[str]) -> np.ndarray:
    feats = []
    for s_raw, a_raw in zip(sense_seq, antisense_seq):
        s = clean_rna_sequence(s_raw)
        a = clean_rna_sequence(a_raw)

        s_l_au, s_r_au = terminal_bias(s)
        a_l_au, a_r_au = terminal_bias(a)

        f = [
            float(len(s)),
            float(len(a)),
            seq_gc_fraction(s),
            seq_gc_fraction(a),
            seq_au_fraction(s),
            seq_au_fraction(a),
            seed_gc(a, 1, 8),
            seed_gc(s, 1, 8),
            dinuc_stability_score(s),
            dinuc_stability_score(a),
            s_l_au,
            s_r_au,
            a_l_au,
            a_r_au,
            abs(len(s) - len(a)),
            abs(seq_gc_fraction(s) - seq_gc_fraction(a)),
        ]
        feats.append(f)

    return np.asarray(feats, dtype=np.float32)


def build_condition_features(raw: SplitRaw) -> np.ndarray:
    """编码实验条件：log 浓度、归一化时长、转染方法/细胞系/物种 one-hot。"""
    n = len(raw.ids)
    dim = 2 + 2 + len(CELL_LINE_VOCAB) + len(SPECIES_VOCAB)
    feats = np.zeros((n, dim), dtype=np.float32)

    feats[:, 0] = np.log1p(np.nan_to_num(raw.concentration, nan=0.0))
    feats[:, 1] = np.nan_to_num(raw.duration_h, nan=36.0) / 48.0

    col = 2
    for i, method in enumerate(raw.transfection_method):
        if method == "Lipofectamine":
            feats[i, col] = 1.0
        elif method == "Free uptake":
            feats[i, col + 1] = 1.0
    col += 2

    cell_to_idx = {name: j for j, name in enumerate(CELL_LINE_VOCAB)}
    for i, cell in enumerate(raw.cell_line):
        idx = cell_to_idx.get(cell)
        if idx is not None:
            feats[i, col + idx] = 1.0
    col += len(CELL_LINE_VOCAB)

    sp_to_idx = {name: j for j, name in enumerate(SPECIES_VOCAB)}
    for i, sp in enumerate(raw.species):
        idx = sp_to_idx.get(sp)
        if idx is not None:
            feats[i, col + idx] = 1.0

    return feats


def read_split_df(args: argparse.Namespace, split: str) -> pd.DataFrame:
    path = Path(args.data_dir) / f"{args.dataset_stem}.{split}.csv"
    cols = [args.id_col, args.target_col, "siRNA_sense_seq", "siRNA_antisense_seq"] + CONDITION_COLS
    if not path.exists():
        raise FileNotFoundError(f"缺少 split 文件: {path}")
    df = pd.read_csv(path, usecols=cols)
    if df[args.id_col].duplicated().any():
        raise ValueError(f"split={split} 存在重复 id")
    return df


def load_npz_feature(args: argparse.Namespace, split: str, suffix: str) -> Tuple[np.ndarray, np.ndarray]:
    path = Path(args.feature_dir) / f"{args.dataset_stem}.{split}.{suffix}.npz"
    if not path.exists():
        raise FileNotFoundError(f"缺少特征文件: {path}")
    with np.load(path, allow_pickle=True) as d:
        ids = d["ids"]
        if ids.dtype == object:
            ids = ids.astype(str)
        emb = d["embeddings"].astype(np.float32, copy=False)
    return ids, emb


def align_feature_by_id(ids_ref: np.ndarray, ids_feat: np.ndarray, emb: np.ndarray, name: str) -> np.ndarray:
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
        raise ValueError(f"{name} 与样本 id 对齐失败，缺失 {miss} 行")
    return out


def load_split_raw(args: argparse.Namespace, split: str) -> SplitRaw:
    df = read_split_df(args, split)

    sense_ids, sense_emb = load_npz_feature(args, split, "siRNA_sense_seq.rnafm")
    antisense_ids, antisense_emb = load_npz_feature(args, split, "siRNA_antisense_seq.rnafm")
    mrna_ids, mrna_emb = load_npz_feature(args, split, "mrna_window_100.mrnafm")

    ids = df[args.id_col].to_numpy()
    sense = align_feature_by_id(ids, sense_ids, sense_emb, "sense")
    antisense = align_feature_by_id(ids, antisense_ids, antisense_emb, "antisense")
    mrna = align_feature_by_id(ids, mrna_ids, mrna_emb, "mrna")

    return SplitRaw(
        ids=ids,
        target=df[args.target_col].to_numpy(dtype=np.float32),
        sense_seq=df["siRNA_sense_seq"].astype(str).tolist(),
        antisense_seq=df["siRNA_antisense_seq"].astype(str).tolist(),
        sense_emb=sense,
        antisense_emb=antisense,
        mrna_emb=mrna,
        concentration=df["siRNA_concentration"].to_numpy(dtype=np.float32),
        duration_h=df["Duration_after_transfection_h"].to_numpy(dtype=np.float32),
        transfection_method=df["Transfection_method"].fillna("").astype(str).tolist(),
        cell_line=df["cell_line_donor"].fillna("").astype(str).tolist(),
        species=df["gene_target_species"].fillna("").astype(str).tolist(),
    )


def make_kfold_indices(n: int, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    if k < 2:
        raise ValueError("k-fold 必须 >= 2")
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    fold_sizes = np.full(k, n // k, dtype=int)
    fold_sizes[: n % k] += 1
    folds = []
    cur = 0
    for fs in fold_sizes:
        val_idx = idx[cur : cur + fs]
        train_idx = np.concatenate([idx[:cur], idx[cur + fs :]])
        folds.append((train_idx, val_idx))
        cur += fs
    return folds


def fit_norm_stats(sense: np.ndarray, antisense: np.ndarray, mrna: np.ndarray, thermo: np.ndarray) -> NormStats:
    emb_cat = np.concatenate([sense, antisense, mrna], axis=1)
    emb_mean = np.nanmean(emb_cat, axis=0)
    emb_std = np.nanstd(emb_cat, axis=0)

    emb_mean = np.where(np.isfinite(emb_mean), emb_mean, 0.0).astype(np.float32)
    emb_std = np.where(np.isfinite(emb_std) & (emb_std > 1e-6), emb_std, 1.0).astype(np.float32)

    thermo_mean = np.mean(thermo, axis=0).astype(np.float32)
    thermo_std = np.std(thermo, axis=0).astype(np.float32)
    thermo_std = np.where(thermo_std > 1e-6, thermo_std, 1.0).astype(np.float32)

    return NormStats(emb_mean=emb_mean, emb_std=emb_std, thermo_mean=thermo_mean, thermo_std=thermo_std)


def apply_norm(
    sense: np.ndarray,
    antisense: np.ndarray,
    mrna: np.ndarray,
    thermo: np.ndarray,
    stats: NormStats,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s_dim = sense.shape[1]
    a_dim = antisense.shape[1]

    emb = np.concatenate([sense, antisense, mrna], axis=1)
    emb = (emb - stats.emb_mean) / stats.emb_std
    emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)

    s = emb[:, :s_dim].astype(np.float32, copy=False)
    a = emb[:, s_dim : s_dim + a_dim].astype(np.float32, copy=False)
    m = emb[:, s_dim + a_dim :].astype(np.float32, copy=False)

    t = (thermo - stats.thermo_mean) / stats.thermo_std
    t = np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    m_missing = np.isnan(mrna).all(axis=1).astype(np.float32)[:, None]
    return s, a, m, t, m_missing


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    t = y_true - y_true.mean()
    p = y_pred - y_pred.mean()
    den = math.sqrt(float((t * t).sum() * (p * p).sum()))
    if den == 0:
        return 0.0
    return float((t * p).sum() / den)


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rt = pd.Series(y_true).rank(method="average").to_numpy()
    rp = pd.Series(y_pred).rank(method="average").to_numpy()
    return pearson_corr(rt, rp)


def roc_auc_binary(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> float:
    """AUC-ROC：positive = y_true < threshold（越低越有效的 siRNA），基于 Mann-Whitney U。"""
    binary = (y_true < threshold).astype(np.float64)
    n_pos = int(binary.sum())
    n_neg = len(binary) - n_pos
    if n_pos < 2 or n_neg < 2:
        return float("nan")
    score = (-y_pred).astype(np.float64)
    order = np.argsort(score)
    binary_sorted = binary[order]
    ranks = np.arange(1, len(binary) + 1, dtype=np.float64)
    pos_rank_sum = float(ranks[binary_sorted == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def precision_at_k(y_true: np.ndarray, y_pred: np.ndarray, threshold: float, k_frac: float) -> float:
    """选取模型预测最有效的 top-k% 样本，计算精确率（y_true < threshold 视为有效）。"""
    k = max(1, int(len(y_true) * k_frac))
    top_k_idx = np.argsort(y_pred)[:k]
    return float((y_true[top_k_idx] < threshold).sum()) / k


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_res = float((err * err).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else float("nan")
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson": pearson_corr(y_true, y_pred),
        "spearman": spearman_corr(y_true, y_pred),
        "auc_30": roc_auc_binary(y_true, y_pred, threshold=30.0),
        "auc_50": roc_auc_binary(y_true, y_pred, threshold=50.0),
        "prec_at_10pct": precision_at_k(y_true, y_pred, threshold=30.0, k_frac=0.1),
    }


def selection_score(metric: Dict[str, float], selection_metric: str) -> float:
    """统一早停/选模分数：返回值越大越好。"""
    if selection_metric == "spearman":
        raw = float(metric.get("spearman", float("nan")))
        return raw if math.isfinite(raw) else float("-inf")
    if selection_metric == "rmse":
        raw = float(metric.get("rmse", float("nan")))
        return -raw if math.isfinite(raw) else float("-inf")
    raise ValueError(f"不支持的 selection_metric: {selection_metric}")


def append_experiment_row(exp_csv: Path, exp_row: Dict[str, object]) -> None:
    """向 experiments.csv 追加一行，并在字段演进时自动对齐历史表头。"""

    def _to_text(v: object) -> str:
        if v is None:
            return ""
        return str(v)

    row_keys = list(exp_row.keys())
    exp_csv.parent.mkdir(parents=True, exist_ok=True)

    if not exp_csv.exists():
        pd.DataFrame([exp_row], columns=row_keys).to_csv(exp_csv, index=False)
        return

    with exp_csv.open("r", encoding="utf-8", newline="") as f:
        records = list(csv.reader(f))

    if not records:
        pd.DataFrame([exp_row], columns=row_keys).to_csv(exp_csv, index=False)
        return

    header = records[0]
    data_rows = records[1:]

    extra_keys = [k for k in row_keys if k not in header]
    max_row_len = max((len(r) for r in data_rows), default=len(header))
    target_len = max(len(header) + len(extra_keys), max_row_len)
    needs_migration = bool(extra_keys) or any(len(r) != len(header) for r in data_rows)

    if not needs_migration:
        with exp_csv.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([_to_text(exp_row.get(col, "")) for col in header])
        return

    new_header = header + extra_keys
    if len(new_header) < target_len:
        # 兜底处理：保留未知额外列，避免历史数据被截断。
        new_header += [f"extra_col_{i + 1}" for i in range(target_len - len(new_header))]

    aligned_rows: List[List[str]] = []
    for row in data_rows:
        if len(row) < len(new_header):
            row = row + [""] * (len(new_header) - len(row))
        elif len(row) > len(new_header):
            row = row[: len(new_header)]
        aligned_rows.append(row)

    aligned_rows.append([_to_text(exp_row.get(col, "")) for col in new_header])

    tmp_csv = exp_csv.with_name(f"{exp_csv.name}.tmp")
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(new_header)
        writer.writerows(aligned_rows)
    tmp_csv.replace(exp_csv)


def corr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred_c = pred - pred.mean()
    target_c = target - target.mean()
    denom = torch.sqrt((pred_c.square().sum() * target_c.square().sum()).clamp_min(eps))
    corr = (pred_c * target_c).sum() / denom
    return 1.0 - corr


def build_loader(
    s: np.ndarray,
    a: np.ndarray,
    m: np.ndarray,
    t: np.ndarray,
    m_missing: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(s),
        torch.from_numpy(a),
        torch.from_numpy(m),
        torch.from_numpy(t),
        torch.from_numpy(m_missing),
        torch.from_numpy(y),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_epochs = max(1, total_epochs)
    warmup_epochs = max(0, warmup_epochs)

    def _lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)

        if total_epochs <= warmup_epochs + 1:
            return 1.0

        progress = (epoch - warmup_epochs) / float(total_epochs - warmup_epochs - 1)
        progress = float(min(max(progress, 0.0), 1.0))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def postprocess_pred(pred: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    if args.disable_target_clip:
        return pred
    return np.clip(pred, args.target_min, args.target_max)


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for s, a, m, t, m_missing, _ in loader:
            s = s.to(device)
            a = a.to(device)
            m = m.to(device)
            t = t.to(device)
            m_missing = m_missing.to(device)
            pred = model(s, a, m, t, m_missing).detach().cpu().numpy()
            out.append(pred)
    return np.concatenate(out, axis=0)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] cuda 不可用，自动回退 cpu")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    use_amp = bool(args.use_amp and device.type == "cuda")
    use_pin_memory = device.type == "cuda"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw = load_split_raw(args, "train")
    val_raw = load_split_raw(args, "val")
    test_raw = load_split_raw(args, "test")

    train_thermo = np.concatenate([
        build_thermo_features(train_raw.sense_seq, train_raw.antisense_seq),
        build_condition_features(train_raw),
    ], axis=1)
    val_thermo = np.concatenate([
        build_thermo_features(val_raw.sense_seq, val_raw.antisense_seq),
        build_condition_features(val_raw),
    ], axis=1)
    test_thermo = np.concatenate([
        build_thermo_features(test_raw.sense_seq, test_raw.antisense_seq),
        build_condition_features(test_raw),
    ], axis=1)

    total_models = args.k_folds * args.repeats
    if total_models <= 0:
        raise ValueError("k-folds * repeats 必须 > 0")

    oof_sum = np.zeros(len(train_raw.ids), dtype=np.float32)
    oof_count = np.zeros(len(train_raw.ids), dtype=np.int32)
    val_pred_sum = np.zeros(len(val_raw.ids), dtype=np.float32)
    test_pred_sum = np.zeros(len(test_raw.ids), dtype=np.float32)
    fold_summaries = []

    model_counter = 0
    for rep in range(args.repeats):
        rep_seed = args.seed + rep * 97
        kfold = make_kfold_indices(len(train_raw.ids), args.k_folds, rep_seed)

        for fold, (tr_idx, va_idx) in enumerate(kfold, start=1):
            model_counter += 1
            print(f"\n===== Repeat {rep + 1}/{args.repeats} Fold {fold}/{args.k_folds} (model {model_counter}/{total_models}) =====")

            tr_sense = train_raw.sense_emb[tr_idx]
            tr_anti = train_raw.antisense_emb[tr_idx]
            tr_mrna = train_raw.mrna_emb[tr_idx]
            tr_thermo = train_thermo[tr_idx]
            tr_y = train_raw.target[tr_idx]

            va_sense = train_raw.sense_emb[va_idx]
            va_anti = train_raw.antisense_emb[va_idx]
            va_mrna = train_raw.mrna_emb[va_idx]
            va_thermo = train_thermo[va_idx]
            va_y = train_raw.target[va_idx]

            y_mean = float(tr_y.mean())
            y_std = float(tr_y.std())
            if y_std < 1e-6:
                y_std = 1.0

            tr_y_n = ((tr_y - y_mean) / y_std).astype(np.float32)
            va_y_n = ((va_y - y_mean) / y_std).astype(np.float32)
            val_y_n = ((val_raw.target - y_mean) / y_std).astype(np.float32)
            test_y_n = ((test_raw.target - y_mean) / y_std).astype(np.float32)

            norm = fit_norm_stats(tr_sense, tr_anti, tr_mrna, tr_thermo)
            tr_s, tr_a, tr_m, tr_t, tr_mm = apply_norm(tr_sense, tr_anti, tr_mrna, tr_thermo, norm)
            va_s, va_a, va_m, va_t, va_mm = apply_norm(va_sense, va_anti, va_mrna, va_thermo, norm)
            val_s, val_a, val_m, val_t, val_mm = apply_norm(
                val_raw.sense_emb,
                val_raw.antisense_emb,
                val_raw.mrna_emb,
                val_thermo,
                norm,
            )
            te_s, te_a, te_m, te_t, te_mm = apply_norm(
                test_raw.sense_emb,
                test_raw.antisense_emb,
                test_raw.mrna_emb,
                test_thermo,
                norm,
            )

            tr_loader = build_loader(
                tr_s, tr_a, tr_m, tr_t, tr_mm, tr_y_n, args.batch_size, True, args.num_workers, use_pin_memory
            )
            va_loader = build_loader(
                va_s, va_a, va_m, va_t, va_mm, va_y_n, args.batch_size, False, args.num_workers, use_pin_memory
            )
            val_loader = build_loader(
                val_s,
                val_a,
                val_m,
                val_t,
                val_mm,
                val_y_n,
                args.batch_size,
                False,
                args.num_workers,
                use_pin_memory,
            )
            test_loader = build_loader(
                te_s,
                te_a,
                te_m,
                te_t,
                te_mm,
                test_y_n,
                args.batch_size,
                False,
                args.num_workers,
                use_pin_memory,
            )

            model = GatedFusionRegressor(
                sense_dim=tr_s.shape[1],
                antisense_dim=tr_a.shape[1],
                mrna_dim=tr_m.shape[1],
                d_model=args.d_model,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                ff_mult=args.ff_mult,
                dropout=args.dropout,
                thermo_dim=tr_t.shape[1],
                thermo_hidden=args.thermo_hidden,
                se_hidden=args.se_hidden,
                head_hidden_mult=args.head_hidden_mult,
            ).to(device)
            ema = ModelEMA(model, decay=args.ema_decay)

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = build_scheduler(
                optimizer=optimizer,
                total_epochs=args.epochs,
                warmup_epochs=args.warmup_epochs,
                min_lr_ratio=args.min_lr_ratio,
            )
            if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            else:
                scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

            loss_huber = nn.HuberLoss(delta=1.0)

            best_score = float("-inf")
            best_metric_value = float("nan")
            best_epoch = -1
            patience_count = 0
            best_path = out_dir / f"r{rep + 1}_f{fold}.best.pt"

            for epoch in range(1, args.epochs + 1):
                model.train()
                running = 0.0
                total = 0
                lr_now = optimizer.param_groups[0]["lr"]

                for s, a, m, t, m_missing, y in tr_loader:
                    s = s.to(device)
                    a = a.to(device)
                    m = m.to(device)
                    t = t.to(device)
                    m_missing = m_missing.to(device)
                    y = y.to(device)

                    if args.mixup_alpha > 0:
                        lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
                        lam = max(lam, 1.0 - lam)
                        perm = torch.randperm(s.size(0), device=device)
                        s = lam * s + (1.0 - lam) * s[perm]
                        a = lam * a + (1.0 - lam) * a[perm]
                        m = lam * m + (1.0 - lam) * m[perm]
                        t = lam * t + (1.0 - lam) * t[perm]
                        m_missing = torch.clamp(m_missing + m_missing[perm], max=1.0)
                        y = lam * y + (1.0 - lam) * y[perm]

                    optimizer.zero_grad(set_to_none=True)
                    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                        autocast_cm = torch.amp.autocast(device_type="cuda", enabled=use_amp)
                    else:
                        autocast_cm = torch.cuda.amp.autocast(enabled=use_amp)

                    with autocast_cm:
                        pred = model(s, a, m, t, m_missing)
                        l_huber = loss_huber(pred, y)
                        l_corr = corr_loss(pred, y)
                        loss = l_huber + args.corr_loss_weight * l_corr

                    if use_amp:
                        scaler.scale(loss).backward()
                        if args.grad_clip > 0:
                            scaler.unscale_(optimizer)
                            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        if args.grad_clip > 0:
                            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                        optimizer.step()

                    ema.update(model)

                    bs = s.size(0)
                    running += float(loss.detach().cpu().item()) * bs
                    total += bs

                scheduler.step()

                train_loss = running / max(total, 1)

                fold_pred_n = predict(ema.ema_model, va_loader, device)
                fold_pred = fold_pred_n * y_std + y_mean
                fold_pred = postprocess_pred(fold_pred, args)
                fold_metric = regression_metrics(va_y, fold_pred)

                print(
                    f"rep={rep + 1} fold={fold} epoch={epoch:03d} lr={lr_now:.6g} "
                    f"train_loss={train_loss:.4f} cv_rmse={fold_metric['rmse']:.4f} "
                    f"cv_spearman={fold_metric['spearman']:.4f} "
                    f"select({args.selection_metric})={selection_score(fold_metric, args.selection_metric):.4f}"
                )

                cur_score = selection_score(fold_metric, args.selection_metric)
                if cur_score > best_score + args.selection_min_delta:
                    best_score = cur_score
                    best_metric_value = float(fold_metric[args.selection_metric])
                    best_epoch = epoch
                    patience_count = 0
                    torch.save(
                        {
                            "model_state": ema.ema_model.state_dict(),
                            "y_mean": y_mean,
                            "y_std": y_std,
                            "norm": {
                                "emb_mean": norm.emb_mean,
                                "emb_std": norm.emb_std,
                                "thermo_mean": norm.thermo_mean,
                                "thermo_std": norm.thermo_std,
                            },
                        },
                        best_path,
                    )
                else:
                    patience_count += 1

                if patience_count >= args.patience:
                    print(
                        f"rep={rep + 1} fold={fold} early stop at epoch={epoch}, "
                        f"best_epoch={best_epoch}, best_{args.selection_metric}={best_metric_value:.4f}"
                    )
                    break

            if not best_path.exists():
                raise RuntimeError(f"rep={rep + 1} fold={fold} 未保存最佳模型")

            try:
                ckpt = torch.load(best_path, map_location=device, weights_only=False)
            except TypeError:
                ckpt = torch.load(best_path, map_location=device)
            ema.ema_model.load_state_dict(ckpt["model_state"])
            y_mean = float(ckpt["y_mean"])
            y_std = float(ckpt["y_std"])

            best_cv_pred_n = predict(ema.ema_model, va_loader, device)
            best_cv_pred = best_cv_pred_n * y_std + y_mean
            best_cv_pred = postprocess_pred(best_cv_pred, args)
            oof_sum[va_idx] += best_cv_pred
            oof_count[va_idx] += 1

            val_fold_pred_n = predict(ema.ema_model, val_loader, device)
            test_fold_pred_n = predict(ema.ema_model, test_loader, device)

            val_fold_pred = postprocess_pred(val_fold_pred_n * y_std + y_mean, args)
            test_fold_pred = postprocess_pred(test_fold_pred_n * y_std + y_mean, args)

            val_pred_sum += val_fold_pred
            test_pred_sum += test_fold_pred

            cv_metric = regression_metrics(va_y, best_cv_pred)
            fold_summaries.append(
                {
                    "repeat": rep + 1,
                    "fold": fold,
                    "best_epoch": best_epoch,
                    "selection_metric": args.selection_metric,
                    "best_selection_score": best_score,
                    f"best_{args.selection_metric}": best_metric_value,
                    "cv_metrics": cv_metric,
                    "train_rows": int(len(tr_idx)),
                    "valid_rows": int(len(va_idx)),
                }
            )

            if args.save_fold_preds:
                pd.DataFrame({"id": train_raw.ids[va_idx], "y_true": va_y, "y_pred": best_cv_pred}).to_csv(
                    out_dir / f"r{rep + 1}_f{fold}.cv_predictions.csv", index=False
                )

    valid_mask = oof_count > 0
    if not np.all(valid_mask):
        missing_cnt = int((~valid_mask).sum())
        raise RuntimeError(f"OOF 覆盖不完整，缺失 {missing_cnt} 个样本")

    oof_pred = oof_sum / np.maximum(oof_count, 1)
    val_pred = val_pred_sum / float(total_models)
    test_pred = test_pred_sum / float(total_models)

    overall = {
        "oof": regression_metrics(train_raw.target, oof_pred),
        "val": regression_metrics(val_raw.target, val_pred),
        "test": regression_metrics(test_raw.target, test_pred),
    }

    pd.DataFrame({"id": train_raw.ids, "y_true": train_raw.target, "y_pred": oof_pred, "oof_count": oof_count}).to_csv(
        out_dir / "train_oof_predictions.csv", index=False
    )
    pd.DataFrame({"id": val_raw.ids, "y_true": val_raw.target, "y_pred": val_pred}).to_csv(
        out_dir / "val_ensemble_predictions.csv", index=False
    )
    pd.DataFrame({"id": test_raw.ids, "y_true": test_raw.target, "y_pred": test_pred}).to_csv(
        out_dir / "test_ensemble_predictions.csv", index=False
    )

    run_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    summary = {
        "timestamp": run_ts,
        "exp_tag": args.exp_tag,
        "config": {
            "data_dir": args.data_dir,
            "feature_dir": args.feature_dir,
            "dataset_stem": args.dataset_stem,
            "target_col": args.target_col,
            "id_col": args.id_col,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
            "lr": args.lr,
            "min_lr_ratio": args.min_lr_ratio,
            "warmup_epochs": args.warmup_epochs,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "grad_clip": args.grad_clip,
            "seed": args.seed,
            "k_folds": args.k_folds,
            "repeats": args.repeats,
            "total_models": total_models,
            "device": str(device),
            "use_amp": use_amp,
            "ema_decay": args.ema_decay,
            "corr_loss_weight": args.corr_loss_weight,
            "target_clip": not args.disable_target_clip,
            "target_min": args.target_min,
            "target_max": args.target_max,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "n_layers": args.n_layers,
            "ff_mult": args.ff_mult,
            "thermo_hidden": args.thermo_hidden,
            "se_hidden": args.se_hidden,
            "head_hidden_mult": args.head_hidden_mult,
            "mixup_alpha": args.mixup_alpha,
            "selection_metric": args.selection_metric,
            "selection_min_delta": args.selection_min_delta,
            "no_modification_features": True,
        },
        "folds": fold_summaries,
        "metrics": overall,
        "dataset": {
            "train_rows": int(len(train_raw.ids)),
            "val_rows": int(len(val_raw.ids)),
            "test_rows": int(len(test_raw.ids)),
            "train_mrna_missing": int(np.isnan(train_raw.mrna_emb).all(axis=1).sum()),
            "val_mrna_missing": int(np.isnan(val_raw.mrna_emb).all(axis=1).sum()),
            "test_mrna_missing": int(np.isnan(test_raw.mrna_emb).all(axis=1).sum()),
        },
    }

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    exp_row: Dict[str, object] = {"timestamp": run_ts, "exp_tag": args.exp_tag, "output_dir": str(out_dir)}
    for split_name in ["oof", "val", "test"]:
        for mk, mv in overall[split_name].items():
            exp_row[f"{split_name}_{mk}"] = round(mv, 4) if not math.isnan(mv) else ""
    exp_row.update({
        "k_folds": args.k_folds, "repeats": args.repeats, "lr": args.lr,
        "d_model": args.d_model, "n_layers": args.n_layers, "dropout": args.dropout,
        "mixup_alpha": args.mixup_alpha, "batch_size": args.batch_size,
        "weight_decay": args.weight_decay, "thermo_hidden": args.thermo_hidden,
        "se_hidden": args.se_hidden, "head_hidden_mult": args.head_hidden_mult,
        "selection_metric": args.selection_metric, "selection_min_delta": args.selection_min_delta,
    })
    exp_csv = out_dir.parent / "experiments.csv"
    append_experiment_row(exp_csv, exp_row)

    _metric_labels = [
        ("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R²"),
        ("pearson", "Pearson"), ("spearman", "Spearman"),
        ("auc_30", "AUC@30"), ("auc_50", "AUC@50"), ("prec_at_10pct", "Prec@10%"),
    ]
    print("\n" + "=" * 78)
    print(f"  EXPERIMENT RESULT  |  {args.exp_tag or '(no tag)'}  |  {run_ts}")
    print("=" * 78)
    print(f"  {'Metric':<14} {'OOF':>10} {'Val':>10} {'Test':>10}")
    print(f"  {'-'*44}")
    for key, label in _metric_labels:
        o = overall["oof"].get(key, float("nan"))
        v = overall["val"].get(key, float("nan"))
        t = overall["test"].get(key, float("nan"))
        print(f"  {label:<14} {o:>10.4f} {v:>10.4f} {t:>10.4f}")
    print("=" * 78)
    print(f"  Output:      {out_dir}")
    print(f"  Tracking:    {exp_csv}")


if __name__ == "__main__":
    main()
