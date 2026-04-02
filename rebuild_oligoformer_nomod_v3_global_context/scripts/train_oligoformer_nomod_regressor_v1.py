#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DATASET_STEM = "siRNA_Open_Dataset_for_Drug_Discovery_1.0.clean"
GROUP_COL = "gene_target_ncbi_id"
TARGET_COL = "mRNA_remaining_pct"
ID_COL = "id"
ANTI_LEN_COL = "anti_len"
PAD_TOKEN = "<PAD>"
RNA_TOKEN_TO_ID = {PAD_TOKEN: 0, "A": 1, "C": 2, "G": 3, "U": 4, "X": 5}
DNA_COMPLEMENT = str.maketrans("ACGTX", "TGCAX")

CAT_COLS = [
    "cell_line_donor",
    "animal_model",
    "Transfection_method",
    "gene_target_species",
    "concentration_unit",
]

DELTA_G = {
    "AA": -0.93,
    "UU": -0.93,
    "AU": -1.10,
    "UA": -1.33,
    "CU": -2.08,
    "AG": -2.08,
    "CA": -2.11,
    "UG": -2.11,
    "GU": -2.24,
    "AC": -2.24,
    "GA": -2.35,
    "UC": -2.35,
    "CG": -2.36,
    "GG": -3.26,
    "CC": -3.26,
    "GC": -3.42,
    "init": 4.09,
    "endAU": 0.45,
    "sym": 0.43,
}
DELTA_H = {
    "AA": -6.82,
    "UU": -6.82,
    "AU": -9.38,
    "UA": -7.69,
    "CU": -10.48,
    "AG": -10.48,
    "CA": -10.44,
    "UG": -10.44,
    "GU": -11.40,
    "AC": -11.40,
    "GA": -12.44,
    "UC": -12.44,
    "CG": -10.64,
    "GG": -13.39,
    "CC": -13.39,
    "GC": -14.88,
    "init": 3.61,
    "endAU": 3.72,
    "sym": 0.0,
}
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


@dataclass
class RawBatch:
    frame: pd.DataFrame
    numeric: pd.DataFrame
    categoricals: pd.DataFrame
    ids: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    sense_seqs: List[str]
    antisense_seqs: List[str]
    target_windows: List[str]
    guide_seqs: List[str]


@dataclass
class ProcessedBatch:
    ids: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    sense_ids: np.ndarray
    target_ids: np.ndarray
    guide_ids: np.ndarray
    guide_fm: np.ndarray
    target_fm: np.ndarray
    transcript_fm: np.ndarray
    numeric: np.ndarray


def pad_or_crop_feature_batch(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.ndim != 3:
        raise ValueError(f"expected 3D feature batch, got shape={arr.shape}")
    cur_len = int(arr.shape[1])
    if cur_len == target_len:
        return arr.astype(np.float32, copy=False)
    if cur_len > target_len:
        start = max(0, (cur_len - target_len) // 2)
        return arr[:, start : start + target_len, :].astype(np.float32, copy=False)
    out = np.zeros((arr.shape[0], target_len, arr.shape[2]), dtype=np.float32)
    left = (target_len - cur_len) // 2
    out[:, left : left + cur_len, :] = arr.astype(np.float32, copy=False)
    return out


def antisense_length_series(df: pd.DataFrame) -> pd.Series:
    return (
        df["siRNA_antisense_seq"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.replace("T", "U")
        .str.replace(r"[^ACGU]", "", regex=True)
        .str.len()
    )


def with_antisense_len(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[ANTI_LEN_COL] = antisense_length_series(out).astype(np.int16)
    return out


class FoldPreprocessor:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.numeric_cols: List[str] = []
        self.scaler = StandardScaler()
        self.cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    def fit(self, raw: RawBatch) -> "FoldPreprocessor":
        self.numeric_cols = list(raw.numeric.columns)
        self.scaler.fit(raw.numeric[self.numeric_cols].to_numpy(dtype=np.float32))
        self.cat_encoder.fit(raw.categoricals.fillna("__NA__"))
        return self

    def transform(
        self,
        raw: RawBatch,
        guide_fm: np.ndarray,
        target_fm: np.ndarray,
        transcript_fm: np.ndarray,
    ) -> ProcessedBatch:
        numeric = self.scaler.transform(raw.numeric[self.numeric_cols].to_numpy(dtype=np.float32)).astype(
            np.float32, copy=False
        )
        cats = self.cat_encoder.transform(raw.categoricals.fillna("__NA__")).astype(np.float32, copy=False)
        dense = np.concatenate([numeric, cats], axis=1).astype(np.float32, copy=False)
        sense_ids = np.stack([encode_rna(seq, self.args.sense_len) for seq in raw.sense_seqs], axis=0)
        target_ids = np.stack([encode_rna(seq, self.args.target_len) for seq in raw.target_windows], axis=0)
        guide_ids = np.stack([encode_rna(seq, self.args.guide_len) for seq in raw.guide_seqs], axis=0)
        guide_fm = pad_or_crop_feature_batch(guide_fm, self.args.guide_len)
        target_fm = pad_or_crop_feature_batch(target_fm, self.args.target_len)
        return ProcessedBatch(
            ids=raw.ids,
            y=raw.y,
            groups=raw.groups,
            sense_ids=sense_ids,
            target_ids=target_ids,
            guide_ids=guide_ids,
            guide_fm=guide_fm,
            target_fm=target_fm,
            transcript_fm=np.nan_to_num(transcript_fm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False),
            numeric=dense,
        )


class AttentionPool(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.score(x).squeeze(-1)
        if mask is not None:
            mask = mask.bool()
            all_masked = mask.all(dim=1)
            if all_masked.any():
                mask = mask.clone()
                mask[all_masked, 0] = False
            logits = logits.masked_fill(mask, -1e4)
        weights = torch.softmax(logits, dim=-1)
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


def stabilize_pad_mask(mask: torch.Tensor | None) -> torch.Tensor | None:
    if mask is None:
        return None
    mask = mask.bool()
    all_masked = mask.all(dim=1)
    if all_masked.any():
        mask = mask.clone()
        mask[all_masked, 0] = False
    return mask


class FusionSequenceEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        d_model: int,
        conv_channels: int,
        lstm_hidden: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        extra_dim: int = 0,
        extra_hidden: int = 0,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.conv3 = nn.Conv1d(vocab_size, conv_channels // 2, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(vocab_size, conv_channels // 2, kernel_size=5, padding=2)
        self.extra_proj = nn.Linear(extra_dim, extra_hidden) if extra_dim > 0 and extra_hidden > 0 else None
        fusion_dim = d_model + conv_channels + vocab_size
        if self.extra_proj is not None:
            fusion_dim += extra_hidden
        self.input_ln = nn.LayerNorm(fusion_dim)
        self.input_proj = nn.Linear(fusion_dim, d_model)
        self.lstm = nn.LSTM(d_model, lstm_hidden, num_layers=1, bidirectional=True, batch_first=True)
        enc = nn.TransformerEncoderLayer(
            d_model=lstm_hidden * 2,
            nhead=n_heads,
            dim_feedforward=lstm_hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.dropout = nn.Dropout(dropout)
        self.pool = AttentionPool(lstm_hidden * 2)
        self.output_dim = lstm_hidden * 2

    def forward(
        self,
        ids: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        extra_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = ids.shape
        safe_pad_mask = stabilize_pad_mask(pad_mask)
        pos = torch.arange(seq_len, device=ids.device).unsqueeze(0).expand(batch_size, -1)
        onehot = F.one_hot(ids.clamp_max(self.vocab_size - 1), num_classes=self.vocab_size).float()
        conv_input = onehot.transpose(1, 2)
        conv_feat = torch.cat([F.gelu(self.conv3(conv_input)), F.gelu(self.conv5(conv_input))], dim=1).transpose(1, 2)
        token_feat = self.token_emb(ids.clamp_max(self.vocab_size - 1)) + self.pos_emb(pos.clamp_max(self.max_len - 1))
        pieces = [token_feat, conv_feat, onehot]
        if self.extra_proj is not None and extra_feats is not None:
            pieces.append(self.extra_proj(extra_feats))
        x = torch.cat(pieces, dim=-1)
        x = self.input_proj(self.input_ln(x))
        x, _ = self.lstm(x)
        x = self.dropout(x)
        x = self.transformer(x, src_key_padding_mask=safe_pad_mask)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        pooled = self.pool(x, safe_pad_mask)
        return x, pooled


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        query_pad_mask: torch.Tensor | None = None,
        key_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        safe_key_pad_mask = stabilize_pad_mask(key_pad_mask)
        attn_out, _ = self.attn(query=query, key=key_value, value=key_value, key_padding_mask=safe_key_pad_mask)
        x = self.norm1(query + attn_out)
        x = self.norm2(x + self.ff(x))
        if query_pad_mask is not None:
            x = x.masked_fill(query_pad_mask.unsqueeze(-1), 0.0)
        return x


class PairwiseMapHead(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.left_proj = nn.Linear(dim, hidden)
        self.right_proj = nn.Linear(dim, hidden)
        self.out = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.output_dim = hidden

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = (~mask).float()
        return (x * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        left_mask: torch.Tensor | None = None,
        right_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = F.normalize(self.left_proj(left), dim=-1)
        k = F.normalize(self.right_proj(right), dim=-1)
        sim = torch.matmul(q, k.transpose(1, 2))

        if left_mask is None:
            left_mask = torch.zeros(sim.shape[0], sim.shape[1], dtype=torch.bool, device=sim.device)
        if right_mask is None:
            right_mask = torch.zeros(sim.shape[0], sim.shape[2], dtype=torch.bool, device=sim.device)

        valid = (~left_mask.unsqueeze(2)) & (~right_mask.unsqueeze(1))
        sim_fill = sim.masked_fill(~valid, -1e4)
        row_max = sim_fill.max(dim=-1).values
        col_max = sim_fill.max(dim=-2).values
        global_mean = (sim * valid.float()).sum(dim=(1, 2)) / valid.float().sum(dim=(1, 2)).clamp_min(1.0)
        topk = sim_fill.flatten(1).topk(k=min(8, sim_fill.shape[1] * sim_fill.shape[2]), dim=-1).values.mean(dim=-1)
        topk = torch.where(valid.flatten(1).any(dim=1), topk, torch.zeros_like(topk))
        stats = torch.stack(
            [
                self._masked_mean(row_max, left_mask),
                self._masked_mean(col_max, right_mask),
                global_mean,
                topk,
                self._masked_mean(row_max.square(), left_mask).sqrt(),
                self._masked_mean(col_max.square(), right_mask).sqrt(),
            ],
            dim=-1,
        )
        return self.out(stats)


class DropoutMLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, dropout: float, samples: int, out_dim: int = 1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden // 2)
        self.out = nn.Linear(hidden // 2, out_dim)
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(max(1, samples))])

    def _forward_once(self, x: torch.Tensor, dropout: nn.Dropout) -> torch.Tensor:
        x = dropout(self.norm(x))
        x = F.gelu(self.fc1(x))
        x = dropout(x)
        x = F.gelu(self.fc2(x))
        x = dropout(x)
        return self.out(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        preds = [self._forward_once(x, dropout) for dropout in self.dropouts]
        return torch.stack(preds, dim=0).mean(dim=0)


class OligoFormerGlobalContextRegressor(nn.Module):
    def __init__(self, args: argparse.Namespace, numeric_dim: int, rnafm_dim: int) -> None:
        super().__init__()
        self.sense_encoder = FusionSequenceEncoder(
            vocab_size=len(RNA_TOKEN_TO_ID),
            max_len=args.sense_len,
            d_model=args.seq_d_model,
            conv_channels=args.seq_conv_channels,
            lstm_hidden=args.seq_lstm_hidden,
            n_heads=args.seq_n_heads,
            n_layers=args.seq_n_layers,
            dropout=args.dropout,
        )
        self.target_encoder = FusionSequenceEncoder(
            vocab_size=len(RNA_TOKEN_TO_ID),
            max_len=args.target_len,
            d_model=args.seq_d_model,
            conv_channels=args.seq_conv_channels,
            lstm_hidden=args.seq_lstm_hidden,
            n_heads=args.seq_n_heads,
            n_layers=args.seq_n_layers,
            dropout=args.dropout,
            extra_dim=rnafm_dim,
            extra_hidden=args.rnafm_hidden,
        )
        self.guide_encoder = FusionSequenceEncoder(
            vocab_size=len(RNA_TOKEN_TO_ID),
            max_len=args.guide_len,
            d_model=args.seq_d_model,
            conv_channels=args.seq_conv_channels,
            lstm_hidden=args.seq_lstm_hidden,
            n_heads=args.seq_n_heads,
            n_layers=args.seq_n_layers,
            dropout=args.dropout,
            extra_dim=rnafm_dim,
            extra_hidden=args.rnafm_hidden,
        )
        seq_dim = self.sense_encoder.output_dim
        self.guide_to_target = CrossAttentionBlock(seq_dim, args.seq_n_heads, args.dropout)
        self.target_to_guide = CrossAttentionBlock(seq_dim, args.seq_n_heads, args.dropout)
        self.cross_pool = AttentionPool(seq_dim)
        self.guide_target_pair = PairwiseMapHead(seq_dim, args.pair_hidden, args.dropout)
        self.transcript_net = nn.Sequential(
            nn.Linear(rnafm_dim, args.transcript_hidden),
            nn.LayerNorm(args.transcript_hidden),
            nn.GELU(),
            nn.Dropout(args.dropout),
            nn.Linear(args.transcript_hidden, args.transcript_hidden),
            nn.GELU(),
        )
        self.numeric_net = nn.Sequential(
            nn.Linear(numeric_dim, args.numeric_hidden),
            nn.LayerNorm(args.numeric_hidden),
            nn.GELU(),
            nn.Dropout(args.dropout),
            nn.Linear(args.numeric_hidden, args.numeric_hidden),
            nn.GELU(),
        )
        baseline_dim = args.transcript_hidden + args.numeric_hidden
        delta_dim = seq_dim * 9 + args.numeric_hidden + args.pair_hidden + args.transcript_hidden
        cls_dim = baseline_dim + delta_dim + 2
        self.baseline_gate = nn.Sequential(
            nn.LayerNorm(baseline_dim),
            nn.Linear(baseline_dim, baseline_dim),
            nn.Sigmoid(),
        )
        self.delta_gate = nn.Sequential(
            nn.LayerNorm(delta_dim),
            nn.Linear(delta_dim, delta_dim),
            nn.Sigmoid(),
        )
        self.baseline_head = DropoutMLPHead(baseline_dim, max(128, args.head_hidden // 2), args.dropout, args.head_samples)
        self.delta_head = DropoutMLPHead(delta_dim, args.head_hidden, args.dropout, args.head_samples)
        self.cls_head = DropoutMLPHead(cls_dim, args.head_hidden, args.dropout, args.head_samples)

    def forward(
        self,
        sense_ids: torch.Tensor,
        target_ids: torch.Tensor,
        guide_ids: torch.Tensor,
        guide_fm: torch.Tensor,
        target_fm: torch.Tensor,
        transcript_fm: torch.Tensor,
        numeric: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_token = RNA_TOKEN_TO_ID["X"]
        sense_mask = sense_ids.eq(x_token)
        target_mask = target_ids.eq(x_token)
        guide_mask = guide_ids.eq(x_token)

        sense_seq, sense_pool = self.sense_encoder(sense_ids, sense_mask)
        target_seq, target_pool = self.target_encoder(target_ids, target_mask, extra_feats=target_fm)
        guide_seq, guide_pool = self.guide_encoder(guide_ids, guide_mask, extra_feats=guide_fm)

        guide_target_seq = self.guide_to_target(guide_seq, target_seq, guide_mask, target_mask)
        target_guide_seq = self.target_to_guide(target_seq, guide_seq, target_mask, guide_mask)
        guide_target_pool = self.cross_pool(guide_target_seq, guide_mask)
        target_guide_pool = self.cross_pool(target_guide_seq, target_mask)

        guide_pair_feat = self.guide_target_pair(guide_seq, target_seq, guide_mask, target_mask)
        numeric_feat = self.numeric_net(numeric)
        transcript_feat = self.transcript_net(transcript_fm)

        baseline_ctx = torch.cat([transcript_feat, numeric_feat], dim=-1)
        baseline_ctx = baseline_ctx * self.baseline_gate(baseline_ctx)
        delta_ctx = torch.cat(
            [
                sense_pool,
                guide_pool,
                target_pool,
                guide_target_pool,
                target_guide_pool,
                torch.abs(guide_target_pool - target_guide_pool),
                guide_target_pool * target_guide_pool,
                torch.abs(guide_pool - target_pool),
                torch.abs(sense_pool - guide_pool),
                guide_pair_feat,
                numeric_feat,
                transcript_feat,
            ],
            dim=-1,
        )
        delta_ctx = delta_ctx * self.delta_gate(delta_ctx)
        baseline_pred = self.baseline_head(baseline_ctx).squeeze(-1)
        delta_pred = self.delta_head(delta_ctx).squeeze(-1)
        cls_input = torch.cat(
            [baseline_ctx, delta_ctx, baseline_pred.unsqueeze(-1), delta_pred.unsqueeze(-1)],
            dim=-1,
        )
        cls_logit = self.cls_head(cls_input).squeeze(-1)
        reg_pred = baseline_pred + delta_pred
        return reg_pred, cls_logit, baseline_pred, delta_pred


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Global-context no-mod RNA-FM grouped siRNA regressor")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--dataset-stem", default=DATASET_STEM)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.18)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--corr-loss-weight", type=float, default=0.16)
    parser.add_argument("--rank-loss-weight", type=float, default=0.06)
    parser.add_argument("--cls-loss-weight", type=float, default=0.35)
    parser.add_argument("--cls-score-weight", type=float, default=0.15)
    parser.add_argument("--baseline-loss-weight", type=float, default=0.30)
    parser.add_argument("--delta-loss-weight", type=float, default=0.20)
    parser.add_argument("--group-balance-power", type=float, default=0.5)
    parser.add_argument("--cls-threshold", type=float, default=30.0)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--target-min", type=float, default=0.0)
    parser.add_argument("--target-max", type=float, default=100.0)
    parser.add_argument("--train-antisense-len", type=int, default=23)
    parser.add_argument("--eval-antisense-len", type=int, default=23)

    parser.add_argument("--guide-len", type=int, default=24)
    parser.add_argument("--window-flank", type=int, default=0)
    parser.add_argument("--sense-len", type=int, default=21)
    parser.add_argument("--antisense-len", type=int, default=24)
    parser.add_argument("--target-len", type=int, default=72)
    parser.add_argument("--seq-d-model", type=int, default=160)
    parser.add_argument("--seq-conv-channels", type=int, default=160)
    parser.add_argument("--seq-lstm-hidden", type=int, default=96)
    parser.add_argument("--seq-n-heads", type=int, default=8)
    parser.add_argument("--seq-n-layers", type=int, default=3)
    parser.add_argument("--numeric-hidden", type=int, default=160)
    parser.add_argument("--rnafm-hidden", type=int, default=128)
    parser.add_argument("--transcript-hidden", type=int, default=192)
    parser.add_argument("--pair-hidden", type=int, default=96)
    parser.add_argument("--head-hidden", type=int, default=640)
    parser.add_argument("--head-samples", type=int, default=4)

    parser.add_argument("--debug-max-rows", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_rna(raw: object, keep_x: bool = False) -> str:
    text = "" if pd.isna(raw) else str(raw).upper().replace("T", "U")
    allowed = {"A", "C", "G", "U"}
    if keep_x:
        allowed.add("X")
    return "".join(ch for ch in text if ch in allowed)


def clean_dna(raw: object, keep_x: bool = False) -> str:
    text = "" if pd.isna(raw) else str(raw).upper().replace("U", "T")
    allowed = {"A", "C", "G", "T"}
    if keep_x:
        allowed.add("X")
    return "".join(ch for ch in text if ch in allowed)


def dna_to_rna(seq: str) -> str:
    return seq.replace("T", "U")


def reverse_complement_dna(seq: str) -> str:
    return seq.translate(DNA_COMPLEMENT)[::-1]


def reverse_complement_rna(seq: str) -> str:
    return dna_to_rna(reverse_complement_dna(clean_dna(seq, keep_x=True)))


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def seq_fraction(seq: str, bases: Iterable[str]) -> float:
    if not seq:
        return 0.0
    base_set = set(bases)
    return float(sum(ch in base_set for ch in seq)) / float(len(seq))


def longest_run(seq: str, base: str) -> int:
    best = 0
    cur = 0
    for ch in seq:
        if ch == base:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def dinuc_stability(seq: str) -> float:
    if len(seq) < 2:
        return 0.0
    vals = [DINUC_STABILITY.get(seq[i : i + 2], -1.5) for i in range(len(seq) - 1)]
    return float(np.mean(vals))


def seed_gc(seq: str, start: int, end: int) -> float:
    if len(seq) < end:
        return 0.0
    return seq_fraction(seq[start:end], "GC")


def calculate_dgh(seq: str) -> tuple[float, float]:
    dg_all = DELTA_G["init"]
    dg_all += (seq[0] + seq[-1]).count("A") * DELTA_G["endAU"]
    dg_all += (seq[0] + seq[-1]).count("U") * DELTA_G["endAU"]
    dg_all += DELTA_G["sym"] if reverse_complement_rna(seq) == seq else 0.0
    dh_all = DELTA_H["init"]
    dh_all += (seq[0] + seq[-1]).count("A") * DELTA_H["endAU"]
    dh_all += (seq[0] + seq[-1]).count("U") * DELTA_H["endAU"]
    dh_all += DELTA_H["sym"] if reverse_complement_rna(seq) == seq else 0.0
    for i in range(len(seq) - 1):
        pair = seq[i : i + 2]
        dg_all += DELTA_G[pair]
        dh_all += DELTA_H[pair]
    return dg_all, dh_all


def calculate_end_diff(seq: str) -> float:
    left = seq[:2]
    right = seq[-2:]
    count = 0
    if left in {"AC", "AG", "UC", "UG"}:
        count += 1
    elif left in {"GA", "GU", "CA", "CU"}:
        count -= 1
    if right in {"AC", "AG", "UC", "UG"}:
        count += 1
    elif right in {"GA", "GU", "CA", "CU"}:
        count -= 1
    return float(DELTA_G[left] - DELTA_G[right] + count * 0.45)


def oligoformer_td_vector(seq: str) -> Dict[str, float]:
    seq = pad_or_crop_center(clean_rna(seq), 19, pad_char="U")
    dinucs = [seq[i : i + 2] for i in range(len(seq) - 1)]
    dg_all, dh_all = calculate_dgh(seq)
    return {
        "td_ends": calculate_end_diff(seq),
        "td_DG_1": DELTA_G[seq[0:2]],
        "td_DH_1": DELTA_H[seq[0:2]],
        "td_U_1": float(seq[0] == "U"),
        "td_G_1": float(seq[0] == "G"),
        "td_DH_all": dh_all,
        "td_U_all": seq.count("U") / 19.0,
        "td_UU_1": float(seq[0:2] == "UU"),
        "td_G_all": seq.count("G") / 19.0,
        "td_GG_1": float(seq[0:2] == "GG"),
        "td_GC_1": float(seq[0:2] == "GC"),
        "td_GG_all": dinucs.count("GG") / 18.0,
        "td_DG_2": DELTA_G[seq[1:3]],
        "td_UA_all": dinucs.count("UA") / 18.0,
        "td_U_2": float(seq[1] == "U"),
        "td_C_1": float(seq[0] == "C"),
        "td_CC_all": dinucs.count("CC") / 18.0,
        "td_DG_18": DELTA_G[seq[17:19]],
        "td_CC_1": float(seq[0:2] == "CC"),
        "td_GC_all": dinucs.count("GC") / 18.0,
        "td_CG_1": float(seq[0:2] == "CG"),
        "td_DG_13": DELTA_G[seq[12:14]],
        "td_UU_all": dinucs.count("UU") / 18.0,
        "td_A_19": float(seq[18] == "A"),
    }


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


def encode_rna(seq: str, max_len: int) -> np.ndarray:
    seq = pad_or_crop_center(clean_rna(seq, keep_x=True), max_len, pad_char="X")
    ids = [RNA_TOKEN_TO_ID.get(ch, RNA_TOKEN_TO_ID["X"]) for ch in seq]
    return np.asarray(ids, dtype=np.int64)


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
    min_match: int = 12,
) -> tuple[str, str, Dict[str, float]]:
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
    candidates: List[tuple[str, int]] = []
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


def build_numeric_features(
    row: pd.Series,
    sense: str,
    antisense: str,
    target_window: str,
    guide_seq: str,
    window_meta: Dict[str, float],
) -> Dict[str, float]:
    transcript = clean_rna(row["gene_target_seq"])
    transcript_len = float(max(len(transcript), 1))
    site_start_rel = float(window_meta.get("window_start_rel", 0.0))
    site_center_rel = min(1.0, max(0.0, site_start_rel + 0.5 * len(guide_seq) / transcript_len))
    feats = {
        "sense_len": float(len(sense)),
        "guide_len": float(len(guide_seq)),
        "target_window_len": float(len(target_window)),
        "transcript_len": float(len(transcript)),
        "transcript_log_len": math.log1p(float(len(transcript))),
        "transcript_gc": seq_fraction(transcript, "GC"),
        "transcript_au": seq_fraction(transcript, "AU"),
        "guide_len_frac": float(len(guide_seq)) / transcript_len,
        "target_window_len_frac": float(len(target_window)) / transcript_len,
        "site_center_rel": site_center_rel,
        "guide_gc": seq_fraction(guide_seq, "GC"),
        "guide_au": seq_fraction(guide_seq, "AU"),
        "sense_gc": seq_fraction(sense, "GC"),
        "window_gc": seq_fraction(target_window, "GC"),
        "window_au": seq_fraction(target_window, "AU"),
        "sense_seed_gc": seed_gc(sense, 1, 8),
        "guide_seed_gc": seed_gc(guide_seq, 1, 8),
        "sense_stability": dinuc_stability(sense),
        "guide_stability": dinuc_stability(guide_seq),
        "sense_left_au": 1.0 if sense[:1] in {"A", "U"} else 0.0,
        "sense_right_au": 1.0 if sense[-1:] in {"A", "U"} else 0.0,
        "guide_left_au": 1.0 if guide_seq[:1] in {"A", "U"} else 0.0,
        "guide_right_au": 1.0 if guide_seq[-1:] in {"A", "U"} else 0.0,
        "guide_run_a": float(longest_run(guide_seq, "A")),
        "guide_run_c": float(longest_run(guide_seq, "C")),
        "guide_run_g": float(longest_run(guide_seq, "G")),
        "guide_run_u": float(longest_run(guide_seq, "U")),
        "log_concentration": math.log1p(max(safe_float(row["siRNA_concentration"], 0.0), 0.0)),
        "duration_h": safe_float(row["Duration_after_transfection_h"], 24.0),
        "dose_x_time": math.log1p(max(safe_float(row["siRNA_concentration"], 0.0), 0.0))
        * safe_float(row["Duration_after_transfection_h"], 24.0),
    }
    feats.update(window_meta)
    td_vec = oligoformer_td_vector(guide_seq)
    feats.update(td_vec)
    return feats


def build_raw_batch(df: pd.DataFrame, args: argparse.Namespace) -> RawBatch:
    sense_seqs: List[str] = []
    antisense_seqs: List[str] = []
    target_windows: List[str] = []
    guide_seqs: List[str] = []
    numeric_rows: List[Dict[str, float]] = []

    for _, row in df.iterrows():
        sense = clean_rna(row["siRNA_sense_seq"])
        antisense = clean_rna(row["siRNA_antisense_seq"])
        target_window, guide_seq, window_meta = locate_target_window(
            sense,
            antisense,
            row["gene_target_seq"],
            guide_len=args.guide_len,
            flank=args.window_flank,
        )
        numeric_rows.append(build_numeric_features(row, sense, antisense, target_window, guide_seq, window_meta))
        sense_seqs.append(sense)
        antisense_seqs.append(antisense)
        target_windows.append(target_window)
        guide_seqs.append(guide_seq)

    categoricals = df[CAT_COLS].copy()
    for col in CAT_COLS:
        categoricals[col] = categoricals[col].fillna("__NA__").astype(str)

    return RawBatch(
        frame=df.reset_index(drop=True),
        numeric=pd.DataFrame(numeric_rows).fillna(0.0),
        categoricals=categoricals.reset_index(drop=True),
        ids=df[ID_COL].to_numpy(),
        y=df[TARGET_COL].to_numpy(dtype=np.float32),
        groups=df[GROUP_COL].astype(str).to_numpy(),
        sense_seqs=sense_seqs,
        antisense_seqs=antisense_seqs,
        target_windows=target_windows,
        guide_seqs=guide_seqs,
    )


def slice_raw(raw: RawBatch, idx: np.ndarray) -> RawBatch:
    idx_list = idx.tolist()
    return RawBatch(
        frame=raw.frame.iloc[idx].reset_index(drop=True),
        numeric=raw.numeric.iloc[idx].reset_index(drop=True),
        categoricals=raw.categoricals.iloc[idx].reset_index(drop=True),
        ids=raw.ids[idx],
        y=raw.y[idx],
        groups=raw.groups[idx],
        sense_seqs=[raw.sense_seqs[i] for i in idx_list],
        antisense_seqs=[raw.antisense_seqs[i] for i in idx_list],
        target_windows=[raw.target_windows[i] for i in idx_list],
        guide_seqs=[raw.guide_seqs[i] for i in idx_list],
    )


def read_split(data_dir: Path, dataset_stem: str, split: str) -> pd.DataFrame:
    path = data_dir / f"{dataset_stem}.{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing split file: {path}")
    return pd.read_csv(path)


def load_npz_feature(path: Path, ids_ref: np.ndarray) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(
            f"missing RNA-FM feature file: {path}\n"
            f"Please run: bash /data/design/siRNA/siRNA_score_system_huge/rebuild_oligoformer_nomod_v3_global_context/run_prepare_rnafm_features.sh"
        )
    with np.load(path, allow_pickle=True) as data:
        ids = data["ids"]
        if ids.dtype == object:
            ids = ids.astype(str)
        embeddings = data["embeddings"].astype(np.float32, copy=False)

    if len(ids) == len(ids_ref) and np.array_equal(ids, ids_ref):
        return np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    mapper = {k: i for i, k in enumerate(ids.tolist())}
    out = np.empty((len(ids_ref),) + tuple(embeddings.shape[1:]), dtype=np.float32)
    missing = 0
    for i, ref_id in enumerate(ids_ref):
        idx = mapper.get(ref_id)
        if idx is None:
            out[i] = 0.0
            missing += 1
        else:
            out[i] = embeddings[idx]
    if missing > 0:
        raise ValueError(f"RNA-FM feature alignment failed for {path}, missing rows={missing}")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def load_split_rnafm(
    feature_dir: Path,
    dataset_stem: str,
    split: str,
    ids_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stem = f"{dataset_stem}.{split}.oligoformer_inputs"
    guide_path = feature_dir / f"{stem}.guide_seq.rnafm_token128.npz"
    target_path = feature_dir / f"{stem}.target_window.rnafm_token128.npz"
    transcript_path = feature_dir / f"{stem}.transcript_seq.rnafm_transcript_pooled.npz"
    return (
        load_npz_feature(guide_path, ids_ref),
        load_npz_feature(target_path, ids_ref),
        load_npz_feature(transcript_path, ids_ref),
    )


def reduce_df_for_debug(df: pd.DataFrame, max_rows: int, min_groups: int, seed: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df.copy()
    rng = random.Random(seed)
    groups = df[GROUP_COL].astype(str)
    unique_groups = groups.drop_duplicates().tolist()
    rng.shuffle(unique_groups)
    picked: List[str] = []
    rows = 0
    for group in unique_groups:
        cnt = int((groups == group).sum())
        picked.append(group)
        rows += cnt
        if rows >= max_rows and len(picked) >= min_groups:
            break
    return df.loc[groups.isin(picked)].copy().reset_index(drop=True)


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    t = y_true - y_true.mean()
    p = y_pred - y_pred.mean()
    denom = math.sqrt(float((t * t).sum() * (p * p).sum()))
    if denom <= 1e-12:
        return 0.0
    return float((t * p).sum() / denom)


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rt = pd.Series(y_true).rank(method="average").to_numpy()
    rp = pd.Series(y_pred).rank(method="average").to_numpy()
    return pearson_corr(rt, rp)


def roc_auc_binary(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> float:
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


def roc_auc_from_labels(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.float64)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos < 2 or n_neg < 2:
        return float("nan")
    order = np.argsort(scores.astype(np.float64))
    labels_sorted = labels[order]
    ranks = np.arange(1, len(labels) + 1, dtype=np.float64)
    pos_rank_sum = float(ranks[labels_sorted == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def precision_at_k(y_true: np.ndarray, y_pred: np.ndarray, threshold: float, frac: float) -> float:
    k = max(1, int(len(y_true) * frac))
    top_idx = np.argsort(y_pred)[:k]
    return float((y_true[top_idx] < threshold).sum()) / float(k)


def multitask_metrics(y_true: np.ndarray, y_pred: np.ndarray, cls_prob: np.ndarray, cls_threshold: float) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_res = float((err * err).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else float("nan")
    cls_labels = (y_true < cls_threshold).astype(np.float64)
    auc_30_reg = roc_auc_binary(y_true, y_pred, threshold=cls_threshold)
    auc_30_cls = roc_auc_from_labels(cls_labels, cls_prob)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson": pearson_corr(y_true, y_pred),
        "spearman": spearman_corr(y_true, y_pred),
        "auc_30": auc_30_cls if np.isfinite(auc_30_cls) else auc_30_reg,
        "auc_30_reg": auc_30_reg,
        "auc_30_cls": auc_30_cls,
        "auc_50": roc_auc_binary(y_true, y_pred, threshold=50.0),
        "prec_at_10pct": precision_at_k(y_true, y_pred, threshold=cls_threshold, frac=0.10),
        "cls_pos_rate_30": float(cls_labels.mean()),
    }


def masked_multitask_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cls_prob: np.ndarray,
    mask: np.ndarray,
    cls_threshold: float,
) -> Dict[str, float]:
    mask = mask.astype(bool)
    if int(mask.sum()) == 0:
        return {
            "rows": 0.0,
            "mae": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "pearson": float("nan"),
            "spearman": float("nan"),
            "auc_30": float("nan"),
            "auc_30_reg": float("nan"),
            "auc_30_cls": float("nan"),
            "auc_50": float("nan"),
            "prec_at_10pct": float("nan"),
            "cls_pos_rate_30": float("nan"),
        }
    out = multitask_metrics(y_true[mask], y_pred[mask], cls_prob[mask], cls_threshold=cls_threshold)
    out["rows"] = float(mask.sum())
    return out


def group_balance_weights(groups: np.ndarray, power: float) -> np.ndarray:
    counts = pd.Series(groups.astype(str)).value_counts().to_dict()
    weights = np.asarray([1.0 / (max(float(counts[g]), 1.0) ** power) for g in groups.astype(str)], dtype=np.float32)
    return weights / max(float(weights.mean()), 1e-6)


def group_mean_targets(y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    series = pd.DataFrame({"y": y.astype(np.float32), "group": groups.astype(str)})
    base = series.groupby("group")["y"].transform("mean").to_numpy(dtype=np.float32)
    delta = y.astype(np.float32) - base
    return base, delta.astype(np.float32, copy=False)


def corr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred_c = pred - pred.mean()
    target_c = target - target.mean()
    denom = torch.sqrt((pred_c.square().sum() * target_c.square().sum()).clamp_min(eps))
    corr = (pred_c * target_c).sum() / denom
    return 1.0 - corr


def pairwise_rank_loss(pred: torch.Tensor, target: torch.Tensor, max_pairs: int = 2048) -> torch.Tensor:
    n = int(pred.shape[0])
    if n < 2:
        return pred.new_tensor(0.0)
    pair_n = min(max_pairs, n * (n - 1) // 2)
    idx1 = torch.randint(0, n, (pair_n,), device=pred.device)
    idx2 = torch.randint(0, n, (pair_n,), device=pred.device)
    keep = idx1 != idx2
    if keep.sum() == 0:
        return pred.new_tensor(0.0)
    idx1 = idx1[keep]
    idx2 = idx2[keep]
    target_sign = torch.sign(target[idx1] - target[idx2])
    valid = target_sign != 0
    if valid.sum() == 0:
        return pred.new_tensor(0.0)
    margin = pred[idx1][valid] - pred[idx2][valid]
    return F.softplus(-target_sign[valid] * margin).mean()


def build_loader(
    batch: ProcessedBatch,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    cls_threshold: float,
    y_reg_override: np.ndarray | None = None,
    y_base_override: np.ndarray | None = None,
    y_delta_override: np.ndarray | None = None,
    sample_weight_override: np.ndarray | None = None,
) -> DataLoader:
    y_reg = batch.y[indices] if y_reg_override is None else y_reg_override
    y_base = np.zeros(len(indices), dtype=np.float32) if y_base_override is None else y_base_override.astype(np.float32, copy=False)
    y_delta = np.zeros(len(indices), dtype=np.float32) if y_delta_override is None else y_delta_override.astype(np.float32, copy=False)
    y_cls = (batch.y[indices] < cls_threshold).astype(np.float32)
    sample_weight = (
        np.ones(len(indices), dtype=np.float32)
        if sample_weight_override is None
        else sample_weight_override.astype(np.float32, copy=False)
    )
    ds = TensorDataset(
        torch.from_numpy(batch.sense_ids[indices]),
        torch.from_numpy(batch.target_ids[indices]),
        torch.from_numpy(batch.guide_ids[indices]),
        torch.from_numpy(batch.guide_fm[indices]),
        torch.from_numpy(batch.target_fm[indices]),
        torch.from_numpy(batch.transcript_fm[indices]),
        torch.from_numpy(batch.numeric[indices]),
        torch.from_numpy(y_reg.astype(np.float32)),
        torch.from_numpy(y_base),
        torch.from_numpy(y_delta),
        torch.from_numpy(y_cls),
        torch.from_numpy(sample_weight),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out_reg: List[np.ndarray] = []
    out_cls: List[np.ndarray] = []
    with torch.no_grad():
        for sense, target, guide, guide_fm, target_fm, transcript_fm, numeric, _, _, _, _, _ in loader:
            reg_pred, cls_logit, _, _ = model(
                sense.to(device),
                target.to(device),
                guide.to(device),
                guide_fm.to(device),
                target_fm.to(device),
                transcript_fm.to(device),
                numeric.to(device),
            )
            out_reg.append(reg_pred.detach().cpu().numpy())
            out_cls.append(torch.sigmoid(cls_logit).detach().cpu().numpy())
    return (
        np.concatenate(out_reg, axis=0).astype(np.float32, copy=False),
        np.concatenate(out_cls, axis=0).astype(np.float32, copy=False),
    )


def train_fold(
    train_batch: ProcessedBatch,
    valid_batch: ProcessedBatch,
    args: argparse.Namespace,
    device: torch.device,
    numeric_dim: int,
    seed: int,
) -> tuple[nn.Module, Dict[str, float], int]:
    set_seed(seed)
    use_amp = bool(args.use_amp and device.type == "cuda")
    pin_memory = device.type == "cuda"

    y_mean = float(train_batch.y.mean())
    y_std = float(train_batch.y.std())
    if y_std < 1e-6:
        y_std = 1.0
    train_y_n = ((train_batch.y - y_mean) / y_std).astype(np.float32)
    valid_y_n = ((valid_batch.y - y_mean) / y_std).astype(np.float32)
    train_base_n, train_delta_n = group_mean_targets(train_y_n, train_batch.groups)
    train_sample_weight = group_balance_weights(train_batch.groups, power=args.group_balance_power)

    train_loader = build_loader(
        train_batch,
        np.arange(len(train_batch.ids)),
        args.batch_size,
        True,
        args.num_workers,
        pin_memory,
        cls_threshold=args.cls_threshold,
        y_reg_override=train_y_n,
        y_base_override=train_base_n,
        y_delta_override=train_delta_n,
        sample_weight_override=train_sample_weight,
    )
    valid_loader = build_loader(
        valid_batch,
        np.arange(len(valid_batch.ids)),
        args.batch_size,
        False,
        args.num_workers,
        pin_memory,
        cls_threshold=args.cls_threshold,
        y_reg_override=valid_y_n,
    )

    model = OligoFormerGlobalContextRegressor(
        args=args,
        numeric_dim=numeric_dim,
        rnafm_dim=int(train_batch.guide_fm.shape[-1]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else torch.cuda.amp.GradScaler(enabled=use_amp)
    huber = nn.HuberLoss(delta=1.0, reduction="none")
    cls_labels = (train_batch.y < args.cls_threshold).astype(np.float32)
    pos_count = float(cls_labels.sum())
    neg_count = float(len(cls_labels) - pos_count)
    pos_weight = torch.tensor(max(1.0, min(8.0, neg_count / max(pos_count, 1.0))), device=device)

    best_state = None
    best_metrics: Dict[str, float] = {}
    best_epoch = 0
    best_score = float("-inf")
    stale = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for sense, target, guide, guide_fm, target_fm, transcript_fm, numeric, y_reg, y_base, y_delta, y_cls, sample_weight in train_loader:
            sense = sense.to(device)
            target = target.to(device)
            guide = guide.to(device)
            guide_fm = guide_fm.to(device)
            target_fm = target_fm.to(device)
            transcript_fm = transcript_fm.to(device)
            numeric = numeric.to(device)
            y_reg = y_reg.to(device)
            y_base = y_base.to(device)
            y_delta = y_delta.to(device)
            y_cls = y_cls.to(device)
            sample_weight = sample_weight.to(device)

            optimizer.zero_grad(set_to_none=True)
            autocast = torch.amp.autocast(device_type="cuda", enabled=use_amp) if hasattr(torch, "amp") else torch.cuda.amp.autocast(enabled=use_amp)
            with autocast:
                reg_pred, cls_logit, baseline_pred, delta_pred = model(
                    sense,
                    target,
                    guide,
                    guide_fm,
                    target_fm,
                    transcript_fm,
                    numeric,
                )
                reg_loss = huber(reg_pred, y_reg)
                baseline_loss = huber(baseline_pred, y_base)
                delta_loss = huber(delta_pred, y_delta)
                cls_loss = F.binary_cross_entropy_with_logits(
                    cls_logit,
                    y_cls,
                    pos_weight=pos_weight,
                    reduction="none",
                )
                pointwise = (
                    reg_loss
                    + args.baseline_loss_weight * baseline_loss
                    + args.delta_loss_weight * delta_loss
                    + args.cls_loss_weight * cls_loss
                )
                loss = (
                    (pointwise * sample_weight).mean()
                    + args.corr_loss_weight * corr_loss(reg_pred, y_reg)
                    + args.rank_loss_weight * pairwise_rank_loss(delta_pred, y_delta)
                )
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

        scheduler.step()

        valid_pred_n, valid_cls_prob = predict(model, valid_loader, device)
        valid_pred = np.clip(valid_pred_n * y_std + y_mean, args.target_min, args.target_max)
        metrics = multitask_metrics(valid_batch.y, valid_pred, valid_cls_prob, cls_threshold=args.cls_threshold)
        score = metrics["spearman"]
        cls_score = metrics["auc_30_cls"] if np.isfinite(metrics["auc_30_cls"]) else 0.0
        score_finite = float(score + args.cls_score_weight * cls_score) if np.isfinite(score) else float("-inf")
        if best_state is None or score_finite > best_score + 1e-4:
            best_score = score_finite
            best_metrics = metrics
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("training failed to produce a checkpoint")
    model.load_state_dict(best_state)
    return model, best_metrics, best_epoch


def save_pickle(path: Path, payload: object) -> None:
    with path.open("wb") as f:
        pickle.dump(payload, f)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    feature_dir = Path(args.feature_dir)
    model_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] cuda unavailable, fallback to cpu")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    train_df = read_split(data_dir, args.dataset_stem, "train")
    val_df = read_split(data_dir, args.dataset_stem, "val")
    test_df = read_split(data_dir, args.dataset_stem, "test")
    train_df = with_antisense_len(train_df)
    val_df = with_antisense_len(val_df)
    test_df = with_antisense_len(test_df)

    if args.train_antisense_len > 0:
        train_df = train_df.loc[train_df[ANTI_LEN_COL] == args.train_antisense_len].copy().reset_index(drop=True)

    if args.debug_max_rows > 0:
        train_df = reduce_df_for_debug(train_df, args.debug_max_rows, args.folds, args.seed)
        val_df = reduce_df_for_debug(val_df, args.debug_max_rows, min(args.folds, 2), args.seed + 1)
        test_df = reduce_df_for_debug(test_df, args.debug_max_rows, min(args.folds, 2), args.seed + 2)

    train_raw = build_raw_batch(train_df, args)
    val_raw = build_raw_batch(val_df, args)
    test_raw = build_raw_batch(test_df, args)
    train_guide_fm, train_target_fm, train_transcript_fm = load_split_rnafm(feature_dir, args.dataset_stem, "train", train_raw.ids)
    val_guide_fm, val_target_fm, val_transcript_fm = load_split_rnafm(feature_dir, args.dataset_stem, "val", val_raw.ids)
    test_guide_fm, test_target_fm, test_transcript_fm = load_split_rnafm(feature_dir, args.dataset_stem, "test", test_raw.ids)

    group_kfold = GroupKFold(n_splits=args.folds)
    splits = list(group_kfold.split(train_raw.ids, groups=train_raw.groups))

    oof_pred = np.zeros(len(train_raw.ids), dtype=np.float32)
    oof_cls_prob = np.zeros(len(train_raw.ids), dtype=np.float32)
    val_pred_sum = np.zeros(len(val_raw.ids), dtype=np.float32)
    val_cls_prob_sum = np.zeros(len(val_raw.ids), dtype=np.float32)
    test_pred_sum = np.zeros(len(test_raw.ids), dtype=np.float32)
    test_cls_prob_sum = np.zeros(len(test_raw.ids), dtype=np.float32)
    fold_summaries: List[Dict[str, float | int]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
        print(f"\n===== Fold {fold_idx}/{args.folds} =====")
        fold_seed = args.seed + 97 * fold_idx
        tr_raw = slice_raw(train_raw, tr_idx)
        va_raw = slice_raw(train_raw, va_idx)
        tr_guide_fm = train_guide_fm[tr_idx]
        tr_target_fm = train_target_fm[tr_idx]
        tr_transcript_fm = train_transcript_fm[tr_idx]
        va_guide_fm = train_guide_fm[va_idx]
        va_target_fm = train_target_fm[va_idx]
        va_transcript_fm = train_transcript_fm[va_idx]

        preprocessor = FoldPreprocessor(args).fit(tr_raw)
        tr_batch = preprocessor.transform(tr_raw, tr_guide_fm, tr_target_fm, tr_transcript_fm)
        va_batch = preprocessor.transform(va_raw, va_guide_fm, va_target_fm, va_transcript_fm)
        val_batch = preprocessor.transform(val_raw, val_guide_fm, val_target_fm, val_transcript_fm)
        test_batch = preprocessor.transform(test_raw, test_guide_fm, test_target_fm, test_transcript_fm)

        model, cv_metrics, best_epoch = train_fold(
            train_batch=tr_batch,
            valid_batch=va_batch,
            args=args,
            device=device,
            numeric_dim=tr_batch.numeric.shape[1],
            seed=fold_seed,
        )

        pin_memory = device.type == "cuda"
        y_mean = float(tr_batch.y.mean())
        y_std = float(tr_batch.y.std())
        if y_std < 1e-6:
            y_std = 1.0

        va_loader = build_loader(
            va_batch, np.arange(len(va_batch.ids)), args.batch_size, False, args.num_workers, pin_memory, args.cls_threshold
        )
        val_loader = build_loader(
            val_batch, np.arange(len(val_batch.ids)), args.batch_size, False, args.num_workers, pin_memory, args.cls_threshold
        )
        test_loader = build_loader(
            test_batch, np.arange(len(test_batch.ids)), args.batch_size, False, args.num_workers, pin_memory, args.cls_threshold
        )

        va_pred_n, va_cls_prob = predict(model, va_loader, device)
        val_pred_n, val_cls_prob = predict(model, val_loader, device)
        test_pred_n, test_cls_prob = predict(model, test_loader, device)
        va_pred = np.clip(va_pred_n * y_std + y_mean, args.target_min, args.target_max)
        val_pred = np.clip(val_pred_n * y_std + y_mean, args.target_min, args.target_max)
        test_pred = np.clip(test_pred_n * y_std + y_mean, args.target_min, args.target_max)

        oof_pred[va_idx] = va_pred
        oof_cls_prob[va_idx] = va_cls_prob
        val_pred_sum += val_pred
        val_cls_prob_sum += val_cls_prob
        test_pred_sum += test_pred
        test_cls_prob_sum += test_cls_prob

        save_pickle(
            model_dir / f"fold_{fold_idx}.pkl",
            {
                "args": vars(args),
                "preprocessor": preprocessor,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "target_mean": y_mean,
                "target_std": y_std,
                "numeric_dim": int(tr_batch.numeric.shape[1]),
                "mod_vocab_size": 0,
                "rnafm_dim": int(tr_batch.guide_fm.shape[-1]),
                "transcript_dim": int(tr_batch.transcript_fm.shape[-1]),
                "fold": fold_idx,
            },
        )

        fold_summary = {
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "train_rows": int(len(tr_idx)),
            "valid_rows": int(len(va_idx)),
        }
        fold_summary.update(cv_metrics)
        fold_summaries.append(fold_summary)
        print(
            "fold metrics:",
            json.dumps(
                {
                    "spearman": round(cv_metrics["spearman"], 4),
                    "rmse": round(cv_metrics["rmse"], 4),
                    "mae": round(cv_metrics["mae"], 4),
                    "auc_30_cls": round(cv_metrics["auc_30_cls"], 4),
                }
            ),
        )

    val_pred = val_pred_sum / float(args.folds)
    val_cls_prob = val_cls_prob_sum / float(args.folds)
    test_pred = test_pred_sum / float(args.folds)
    test_cls_prob = test_cls_prob_sum / float(args.folds)
    eval_anti_len = args.eval_antisense_len
    train_mask_eval = train_raw.frame[ANTI_LEN_COL].to_numpy(dtype=np.int16) == eval_anti_len
    val_mask_eval = val_raw.frame[ANTI_LEN_COL].to_numpy(dtype=np.int16) == eval_anti_len
    test_mask_eval = test_raw.frame[ANTI_LEN_COL].to_numpy(dtype=np.int16) == eval_anti_len

    metrics = {
        "oof": multitask_metrics(train_raw.y, oof_pred, oof_cls_prob, cls_threshold=args.cls_threshold),
        "val": multitask_metrics(val_raw.y, val_pred, val_cls_prob, cls_threshold=args.cls_threshold),
        "test": multitask_metrics(test_raw.y, test_pred, test_cls_prob, cls_threshold=args.cls_threshold),
        "oof_23only": masked_multitask_metrics(train_raw.y, oof_pred, oof_cls_prob, train_mask_eval, cls_threshold=args.cls_threshold),
        "val_23only": masked_multitask_metrics(val_raw.y, val_pred, val_cls_prob, val_mask_eval, cls_threshold=args.cls_threshold),
        "test_23only": masked_multitask_metrics(test_raw.y, test_pred, test_cls_prob, test_mask_eval, cls_threshold=args.cls_threshold),
    }
    diagnostics = {
        "train_rows": int(len(train_raw.ids)),
        "val_rows": int(len(val_raw.ids)),
        "test_rows": int(len(test_raw.ids)),
        "train_rows_eval_len": int(train_mask_eval.sum()),
        "val_rows_eval_len": int(val_mask_eval.sum()),
        "test_rows_eval_len": int(test_mask_eval.sum()),
        "train_groups": int(pd.Series(train_raw.groups).nunique()),
        "val_groups": int(pd.Series(val_raw.groups).nunique()),
        "test_groups": int(pd.Series(test_raw.groups).nunique()),
        "group_overlap_train_val": int(len(set(train_raw.groups) & set(val_raw.groups))),
        "group_overlap_train_test": int(len(set(train_raw.groups) & set(test_raw.groups))),
        "group_overlap_val_test": int(len(set(val_raw.groups) & set(test_raw.groups))),
        "train_antisense_len_filter": int(args.train_antisense_len),
        "eval_antisense_len": int(args.eval_antisense_len),
    }
    payload = {"config": vars(args), "folds": fold_summaries, "metrics": metrics, "diagnostics": diagnostics}
    (out_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    pd.DataFrame(
        {
            ID_COL: train_raw.ids,
            GROUP_COL: train_raw.groups,
            TARGET_COL: train_raw.y,
            ANTI_LEN_COL: train_raw.frame[ANTI_LEN_COL].to_numpy(),
            "prediction": oof_pred,
            "prob_lt_30": oof_cls_prob,
        }
    ).to_csv(out_dir / "train_oof_predictions.csv", index=False)
    pd.DataFrame(
        {
            ID_COL: val_raw.ids,
            GROUP_COL: val_raw.groups,
            TARGET_COL: val_raw.y,
            ANTI_LEN_COL: val_raw.frame[ANTI_LEN_COL].to_numpy(),
            "prediction": val_pred,
            "prob_lt_30": val_cls_prob,
        }
    ).to_csv(out_dir / "val_ensemble_predictions.csv", index=False)
    pd.DataFrame(
        {
            ID_COL: test_raw.ids,
            GROUP_COL: test_raw.groups,
            TARGET_COL: test_raw.y,
            ANTI_LEN_COL: test_raw.frame[ANTI_LEN_COL].to_numpy(),
            "prediction": test_pred,
            "prob_lt_30": test_cls_prob,
        }
    ).to_csv(out_dir / "test_ensemble_predictions.csv", index=False)

    print("\n===== Final Metrics =====")
    for split_name in ["oof", "val", "test", "val_23only", "test_23only"]:
        split_metrics = metrics[split_name]
        print(
            split_name,
            json.dumps(
                {
                    "spearman": round(split_metrics["spearman"], 4),
                    "rmse": round(split_metrics["rmse"], 4),
                    "mae": round(split_metrics["mae"], 4),
                    "auc_30": round(split_metrics["auc_30"], 4),
                    "auc_30_reg": round(split_metrics["auc_30_reg"], 4),
                    "auc_30_cls": round(split_metrics["auc_30_cls"], 4),
                }
            ),
        )


if __name__ == "__main__":
    main()
