#!/usr/bin/env python
from __future__ import annotations

import __main__
import argparse
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_oligoformer_nomod_regressor_v1 as train_mod


__main__.FoldPreprocessor = train_mod.FoldPreprocessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for v3 global-context huge model")
    parser.add_argument("--input-csv", required=True, help="待预测输入 CSV")
    parser.add_argument("--output-csv", required=True, help="预测输出 CSV")
    parser.add_argument("--feature-dir", required=True, help="RNA-FM 特征输出目录")
    parser.add_argument("--model-dir", required=True, help="模型目录，可传 dual-seed 根目录或单个 seed 目录")
    parser.add_argument("--derived-csv", default=None, help="派生 guide/target/transcript 输入 CSV")
    parser.add_argument("--device", default="cuda", help="推理设备")
    parser.add_argument("--extract-batch-size", type=int, default=128, help="RNA-FM 提特征 batch size")
    parser.add_argument("--batch-size", type=int, default=512, help="预测 batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="预测 dataloader workers")
    parser.add_argument("--rnafm-root", default="/data/design/siRNA/OligoFormer/RNA-FM")
    parser.add_argument("--model-path", default="/data/design/siRNA/OligoFormer/RNA-FM/redevelop/pretrained/RNA-FM_pretrained.pth")
    parser.add_argument("--python-bin", default=sys.executable, help="调用特征提取脚本的 Python")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的派生特征")
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--sense-col", default="siRNA_sense_seq")
    parser.add_argument("--antisense-col", default="siRNA_antisense_seq")
    parser.add_argument("--target-col", default="gene_target_seq")
    parser.add_argument("--group-col", default=train_mod.GROUP_COL)
    parser.add_argument("--target-name-col", default=train_mod.TARGET_COL)
    parser.add_argument("--default-siRNA-concentration", type=float, default=10.0)
    parser.add_argument("--default-duration-after-transfection-h", type=float, default=24.0)
    parser.add_argument("--default-transfection-method", default="Lipofectamine")
    parser.add_argument("--default-cell-line-donor", default="Hep3B Cells")
    parser.add_argument("--default-gene-target-species", default="Homo sapiens")
    parser.add_argument("--default-animal-model", default="")
    parser.add_argument("--default-concentration-unit", default="nM")
    parser.add_argument("--default-gene-target-ncbi-id", default="INFER_TARGET")
    return parser.parse_args()


def normalize_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] cuda 不可用，自动回退到 cpu")
        return "cpu"
    return device


def ensure_condition_columns(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = df.copy()
    rename_map = {
        args.id_col: train_mod.ID_COL,
        args.sense_col: "siRNA_sense_seq",
        args.antisense_col: "siRNA_antisense_seq",
        args.target_col: "gene_target_seq",
    }
    out = out.rename(columns=rename_map)
    required = [train_mod.ID_COL, "siRNA_sense_seq", "siRNA_antisense_seq", "gene_target_seq"]
    missing = [col for col in required if col not in out.columns]
    if missing:
        raise ValueError(f"输入 CSV 缺少必要列: {missing}")

    fill_defaults = {
        "siRNA_concentration": args.default_siRNA_concentration,
        "Duration_after_transfection_h": args.default_duration_after_transfection_h,
        "Transfection_method": args.default_transfection_method,
        "cell_line_donor": args.default_cell_line_donor,
        "gene_target_species": args.default_gene_target_species,
        "animal_model": args.default_animal_model,
        "concentration_unit": args.default_concentration_unit,
        train_mod.GROUP_COL: args.default_gene_target_ncbi_id,
        train_mod.TARGET_COL: 0.0,
    }
    for col, default in fill_defaults.items():
        if col not in out.columns:
            out[col] = default
        else:
            out[col] = out[col].where(out[col].notna(), default)
            if isinstance(default, str):
                mask = out[col].astype(str).str.strip() == ""
                out.loc[mask, col] = default

    if out[train_mod.ID_COL].duplicated().any():
        dup_ids = out.loc[out[train_mod.ID_COL].duplicated(), train_mod.ID_COL].astype(str).tolist()[:5]
        raise ValueError(f"输入 CSV 的 id 存在重复值，示例: {dup_ids}")

    out[train_mod.ID_COL] = out[train_mod.ID_COL].astype(str)
    return out


def discover_model_pickles(model_dir: Path) -> List[Path]:
    if (model_dir / "models").is_dir():
        paths = sorted((model_dir / "models").glob("fold_*.pkl"))
        if paths:
            return paths
    seed_paths = sorted(model_dir.glob("seed*/models/fold_*.pkl"))
    if seed_paths:
        return seed_paths
    raise FileNotFoundError(f"未在模型目录下找到 fold_*.pkl: {model_dir}")


def load_fold_payload(path: Path) -> Dict[str, object]:
    with path.open("rb") as f:
        return pickle.load(f)


def build_derived_df(df: pd.DataFrame, fold_args: argparse.Namespace) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _, row in df.iterrows():
        sense = train_mod.clean_rna(row["siRNA_sense_seq"])
        antisense = train_mod.clean_rna(row["siRNA_antisense_seq"])
        transcript = train_mod.clean_rna(row["gene_target_seq"])
        target_window, guide_seq, meta = train_mod.locate_target_window(
            sense_seq=sense,
            antisense_seq=antisense,
            target_seq=transcript,
            guide_len=int(fold_args.guide_len),
            flank=int(fold_args.window_flank),
        )
        rows.append(
            {
                "id": str(row[train_mod.ID_COL]),
                "guide_seq": guide_seq,
                "target_window": target_window,
                "transcript_seq": transcript,
                "window_found": meta["window_found"],
                "window_exact_found": meta["window_exact_found"],
                "window_match_len": meta["window_match_len"],
                "window_match_frac": meta["window_match_frac"],
                "window_anchor_len": meta["window_anchor_len"],
                "window_start_rel": meta["window_start_rel"],
            }
        )
    return pd.DataFrame(rows)


def run_command(cmd: List[str]) -> None:
    print("执行命令:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def extract_features(
    args: argparse.Namespace,
    derived_csv: Path,
    feature_dir: Path,
    device: str,
) -> None:
    feature_dir.mkdir(parents=True, exist_ok=True)
    input_stem = derived_csv.name.rsplit(".", 1)[0]
    guide_npz = feature_dir / f"{input_stem}.guide_seq.rnafm_token128.npz"
    target_npz = feature_dir / f"{input_stem}.target_window.rnafm_token128.npz"
    transcript_npz = feature_dir / f"{input_stem}.transcript_seq.rnafm_transcript_pooled.npz"

    derived_mtime = derived_csv.stat().st_mtime
    need_oligo = (
        args.overwrite
        or not guide_npz.exists()
        or not target_npz.exists()
        or guide_npz.stat().st_mtime < derived_mtime
        or target_npz.stat().st_mtime < derived_mtime
    )
    need_transcript = (
        args.overwrite
        or not transcript_npz.exists()
        or transcript_npz.stat().st_mtime < derived_mtime
    )

    if need_oligo:
        run_command(
            [
                args.python_bin,
                str(SCRIPT_DIR / "extract_rnafm_token128.py"),
                "--input",
                str(derived_csv),
                "--output-dir",
                str(feature_dir),
                "--seq-cols",
                "guide_seq,target_window",
                "--id-col",
                "id",
                "--device",
                device,
                "--batch-size",
                str(args.extract_batch_size),
                "--rnafm-root",
                args.rnafm_root,
                "--model-path",
                args.model_path,
            ]
        )
    else:
        print("[skip] 复用已存在的 guide/target RNA-FM 特征")

    if need_transcript:
        run_command(
            [
                args.python_bin,
                str(SCRIPT_DIR / "extract_rnafm_transcript_pooled.py"),
                "--input",
                str(derived_csv),
                "--output-dir",
                str(feature_dir),
                "--seq-col",
                "transcript_seq",
                "--id-col",
                "id",
                "--device",
                device,
                "--batch-size",
                "16",
                "--rnafm-root",
                args.rnafm_root,
                "--model-path",
                args.model_path,
            ]
        )
    else:
        print("[skip] 复用已存在的 transcript RNA-FM 特征")


def load_features(feature_dir: Path, derived_csv: Path, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    input_stem = derived_csv.name.rsplit(".", 1)[0]
    return (
        train_mod.load_npz_feature(feature_dir / f"{input_stem}.guide_seq.rnafm_token128.npz", ids),
        train_mod.load_npz_feature(feature_dir / f"{input_stem}.target_window.rnafm_token128.npz", ids),
        train_mod.load_npz_feature(feature_dir / f"{input_stem}.transcript_seq.rnafm_transcript_pooled.npz", ids),
    )


def predict_with_payloads(
    df: pd.DataFrame,
    payloads: List[Dict[str, object]],
    guide_fm: np.ndarray,
    target_fm: np.ndarray,
    transcript_fm: np.ndarray,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    raw_args = argparse.Namespace(**payloads[0]["args"])
    raw_batch = train_mod.build_raw_batch(df, raw_args)
    pred_sum = np.zeros(len(df), dtype=np.float32)
    cls_sum = np.zeros(len(df), dtype=np.float32)
    pin_memory = device.type == "cuda"

    for idx, payload in enumerate(payloads, start=1):
        fold_args = argparse.Namespace(**payload["args"])
        preprocessor = payload["preprocessor"]
        batch = preprocessor.transform(raw_batch, guide_fm, target_fm, transcript_fm)
        loader = train_mod.build_loader(
            batch=batch,
            indices=np.arange(len(batch.ids)),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            cls_threshold=float(fold_args.cls_threshold),
        )
        model = train_mod.OligoFormerGlobalContextRegressor(
            args=fold_args,
            numeric_dim=int(payload["numeric_dim"]),
            rnafm_dim=int(payload["rnafm_dim"]),
        ).to(device)
        model.load_state_dict(payload["state_dict"])
        pred_n, cls_prob = train_mod.predict(model, loader, device)
        pred = np.clip(
            pred_n * float(payload["target_std"]) + float(payload["target_mean"]),
            float(fold_args.target_min),
            float(fold_args.target_max),
        )
        pred_sum += pred.astype(np.float32, copy=False)
        cls_sum += cls_prob.astype(np.float32, copy=False)
        print(f"[{idx}/{len(payloads)}] done: fold={payload.get('fold', 'na')} source={payload.get('fold_path', 'na')}")

    denom = float(max(len(payloads), 1))
    return pred_sum / denom, cls_sum / denom


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv).expanduser()
    output_csv = Path(args.output_csv).expanduser()
    feature_dir = Path(args.feature_dir).expanduser()
    model_dir = Path(args.model_dir).expanduser()
    derived_csv = Path(args.derived_csv).expanduser() if args.derived_csv else output_csv.parent / "step11_huge_model_derived_inputs.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    derived_csv.parent.mkdir(parents=True, exist_ok=True)

    device_name = normalize_device(args.device)
    device = torch.device(device_name)
    torch.set_float32_matmul_precision("high")

    input_df = pd.read_csv(input_csv)
    infer_df = ensure_condition_columns(input_df, args)

    fold_paths = discover_model_pickles(model_dir)
    payloads: List[Dict[str, object]] = []
    for path in fold_paths:
        payload = load_fold_payload(path)
        payload["fold_path"] = str(path)
        payloads.append(payload)

    if not payloads:
        raise RuntimeError(f"模型目录中没有可用的 fold payload: {model_dir}")

    derived_df = build_derived_df(infer_df, argparse.Namespace(**payloads[0]["args"]))
    derived_df.to_csv(derived_csv, index=False)
    print(f"派生输入已保存: {derived_csv}")

    extract_features(args=args, derived_csv=derived_csv, feature_dir=feature_dir, device=device_name)
    guide_fm, target_fm, transcript_fm = load_features(feature_dir, derived_csv, infer_df[train_mod.ID_COL].to_numpy())

    pred, cls_prob = predict_with_payloads(
        df=infer_df,
        payloads=payloads,
        guide_fm=guide_fm,
        target_fm=target_fm,
        transcript_fm=transcript_fm,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )

    out_df = pd.DataFrame(
        {
            train_mod.ID_COL: infer_df[train_mod.ID_COL].astype(str).to_numpy(),
            "y_pred": pred.astype(np.float32, copy=False),
            "prob_lt_30": cls_prob.astype(np.float32, copy=False),
        }
    )
    out_df.to_csv(output_csv, index=False)
    print(f"样本数: {len(out_df)}")
    print(f"模型数: {len(payloads)}")
    print(f"输出: {output_csv}")


if __name__ == "__main__":
    main()
