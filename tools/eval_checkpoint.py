#!/usr/bin/env python3
"""Evaluate a checkpoint on the held-out test set and save summary metrics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchpack import distributed as dist

from tools.run_mcnemar_analysis import run_model_inference

REPO_ROOT = Path(__file__).resolve().parents[1]


def f1_pos_neg(pred, gt):
    pred = pred.astype(float)
    gt = gt.astype(float)

    pos_idx = gt == 1
    recall_pos = pred[pos_idx].sum() / (gt[pos_idx].sum() + 1e-6)
    precision_pos = pred[pos_idx].sum() / (pred.sum() + 1e-6)
    f1_pos = 2 * precision_pos * recall_pos / (precision_pos + recall_pos + 1e-6)

    neg_idx = gt == 0
    recall_neg = (1 - pred[neg_idx]).sum() / ((1 - gt[neg_idx]).sum() + 1e-6)
    precision_neg = (1 - pred[neg_idx]).sum() / ((1 - pred).sum() + 1e-6)
    f1_neg = 2 * precision_neg * recall_neg / (precision_neg + recall_neg + 1e-6)
    return float(f1_pos), float(f1_neg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Testing config path")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path relative to runs_review/")
    parser.add_argument("--load-dims", type=int, default=6, choices=[3, 6])
    parser.add_argument("--val-subsample-mode", default="fps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--backbone-type", default=None)
    parser.add_argument("--runs-root", default="runs_review")
    args = parser.parse_args()

    os.environ.setdefault("NCCL_DEBUG", "WARN")
    dist.init()
    if dist.local_rank() != 0:
        return

    cfg_path = REPO_ROOT / args.config
    df = run_model_inference(
        cfg_path=str(cfg_path),
        checkpoint_rel=args.checkpoint,
        load_dims=args.load_dims,
        val_subsample_mode=args.val_subsample_mode,
        seed=args.seed,
        backbone_type=args.backbone_type,
        runs_root=args.runs_root,
    )

    pred = df["predicted_label"].values.astype(int)
    gt = df["ground_truth_label"].values.astype(int)
    f1_pos, f1_neg = f1_pos_neg(pred, gt)
    metrics = {
        "acc_mean": float((pred == gt).mean()),
        "f1_pos": f1_pos,
        "f1_neg": f1_neg,
        "num_pairs": int(len(df)),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
