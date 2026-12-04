#!/usr/bin/env python3
"""Run McNemar's test: CALM-Net (ED_DualReID) vs backbone baselines on the Re-ID test set."""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from mmengine.config import Config

from torchpack import distributed as dist

from mmdet.apis import multi_gpu_test
from mmdet.datasets import build_dataloader, build_dataset
from mmcv.parallel import MMDistributedDataParallel
from mmcv.runner import load_checkpoint

from mmdet3d.models import build_model
from tools.train import apply_dataset_overrides

REPO_ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = REPO_ROOT / "outputs" / "test_predictions"
RESULTS_DIR = REPO_ROOT / "results"

BASELINES = [
    ("PointNet", "pointnet_ed", "260710_072845_pointnet_ed/best_val_match_acc_epoch_1910"),
    ("PointNeXt", "pointnext_ed", "260713_015555_pointnext_ed/best_val_match_acc_epoch_1910"),
    ("DGCNN", "dgcnn_ed", "260713_015747_dgcnn_ed/best_val_match_acc_epoch_1960"),
    ("DeepGCN", "deepgcn_ed", "260713_015938_deepgcn_ed/best_val_match_acc_epoch_1970"),
    ("Point Transformer", "pointtransformer_ed", "260713_022846_pointtransformer_ed/best_val_match_acc_epoch_1980"),
]

CALM_NET = (
    "CALM-Net",
    "mpfan",
    "260708_011025_mpfan (ED_DualReID)/best_val_match_acc_epoch_1960",
)

ALL_MODELS = BASELINES + [CALM_NET]

DEFAULT_SEED = 66


def set_global_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_pair_ids(dataset):
    pair_ids = []
    for sample in dataset.val_positives:
        pair_ids.append(f"POS_{sample['tok']}_{sample['o1']}_{sample['o2']}")
    for sample in dataset.val_negatives:
        pair_ids.append(
            f"NEG_{sample['tok1']}_{sample['o1']}_{sample['tok2']}_{sample['o2']}"
        )
    return pair_ids


def accumulate_match_results(raw_results):
    results_accum = {}
    device_id = torch.cuda.current_device()
    for batch in raw_results:
        for key, value in batch.items():
            if value is not None:
                results_accum.setdefault(key, []).append(value.to(device_id))
    return {key: torch.cat(values, dim=0) for key, values in results_accum.items()}


def results_to_dataframe(pair_ids, accumulated):
    probs = torch.sigmoid(accumulated["val_match_preds"]).cpu().numpy()
    gt = accumulated["val_match_gt"].cpu().numpy().astype(int)
    pred_labels = (probs >= 0.5).astype(int)
    return pd.DataFrame(
        {
            "pair_id": pair_ids,
            "ground_truth_label": gt,
            "predicted_prob": probs,
            "predicted_label": pred_labels,
        }
    )


def build_test_dataloader(cfg):
    test_cfg = cfg.data.test
    dataset = build_dataset(test_cfg, dict(test_mode=True))
    val_samples_per_gpu = cfg.data.get("val_samples_per_gpu", 1)
    dataloader = build_dataloader(
        dataset,
        samples_per_gpu=val_samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=True,
        shuffle=False,
        persistent_workers=False,
        prefetch_factor=4,
    )
    return dataset, dataloader


def run_model_inference(
    cfg_path, checkpoint_rel, load_dims, val_subsample_mode, seed=DEFAULT_SEED,
    backbone_type=None, runs_root="runs",
):
    cfg = Config.fromfile(cfg_path)
    apply_dataset_overrides(cfg, load_dims, val_subsample_mode)
    cfg.seed = seed
    if backbone_type is not None:
        if backbone_type == "ED_DualReID":
            cfg.model.backbone = dict(type=backbone_type, ED_conv_out=4)
        else:
            cfg.model.backbone = dict(type=backbone_type)
    set_global_seed(seed, deterministic=cfg.get("deterministic", False))

    dataset, dataloader = build_test_dataloader(cfg)
    pair_ids = build_pair_ids(dataset)

    model = build_model(cfg.model)
    model.init_weights()
    checkpoint_path = REPO_ROOT / runs_root / f"{checkpoint_rel}.pth"
    load_checkpoint(model, str(checkpoint_path), map_location="cpu")

    model = MMDistributedDataParallel(
        model.cuda(),
        device_ids=[torch.cuda.current_device()],
        broadcast_buffers=False,
        find_unused_parameters=cfg.get("find_unused_parameters", False),
    )
    model.eval()

    tmpdir = str(REPO_ROOT / "runs" / ".mcnemar_eval_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    raw_results = multi_gpu_test(model, dataloader, tmpdir=tmpdir, gpu_collect=False)
    accumulated = accumulate_match_results(raw_results)

    if len(pair_ids) != accumulated["val_match_preds"].shape[0]:
        raise RuntimeError(
            f"Prediction count mismatch: {len(pair_ids)} pairs vs "
            f"{accumulated['val_match_preds'].shape[0]} predictions"
        )

    return results_to_dataframe(pair_ids, accumulated)


def save_or_load_predictions(
    display_name,
    file_slug,
    config_slug,
    checkpoint_rel,
    load_dims,
    val_subsample_mode,
    seed=DEFAULT_SEED,
    force_rerun=False,
):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = PRED_DIR / f"{file_slug}.csv"
    out_parquet = PRED_DIR / f"{file_slug}.parquet"

    if out_csv.exists() and not force_rerun:
        print(f"[reuse] {display_name}: {out_csv}")
        return pd.read_csv(out_csv)

    print(f"[infer] {display_name} -> {out_csv}")
    t0 = time.time()
    cfg_rel_path = (
        REPO_ROOT
        / "configs_reid"
        / "reid_nuscenes_pts"
        / "testing"
        / f"testing_{config_slug}.py"
    )
    df = run_model_inference(
        cfg_path=str(cfg_rel_path),
        checkpoint_rel=checkpoint_rel,
        load_dims=load_dims,
        val_subsample_mode=val_subsample_mode,
        seed=seed,
    )
    df.to_csv(out_csv, index=False)
    df.to_parquet(out_parquet, index=False)
    print(f"  saved {len(df)} rows in {time.time() - t0:.1f}s")
    return df


def assert_aligned_pair_order(prediction_frames):
    reference = prediction_frames["calm_net"]["pair_id"].tolist()
    for slug, df in prediction_frames.items():
        if slug == "calm_net":
            continue
        current = df["pair_id"].tolist()
        if current != reference:
            raise AssertionError(f"pair_id ordering mismatch for {slug}")


def build_contingency(calm_df, baseline_df):
    calm_correct = calm_df["predicted_label"].values == calm_df["ground_truth_label"].values
    base_correct = baseline_df["predicted_label"].values == baseline_df["ground_truth_label"].values

    a = int(np.sum(calm_correct & base_correct))
    b = int(np.sum(~calm_correct & base_correct))
    c = int(np.sum(calm_correct & ~base_correct))
    d = int(np.sum(~calm_correct & ~base_correct))
    table = np.array([[a, b], [c, d]])
    return table, b, c


def run_mcnemar(table, b, c):
    from statsmodels.stats.contingency_tables import mcnemar

    exact = (b + c) < 25
    result = mcnemar(table, exact=exact, correction=True)
    return result.statistic, result.pvalue, exact


def holm_bonferroni(p_values):
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        raw = p_values[idx]
        adj = min(1.0, raw * (m - rank))
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted


def bootstrap_accuracy(df, n_bootstrap=2000, seed=DEFAULT_SEED):
    rng = np.random.default_rng(seed)
    gt = df["ground_truth_label"].values
    pred = df["predicted_label"].values
    correct = (pred == gt).astype(float)
    n = len(correct)
    samples = rng.integers(0, n, size=(n_bootstrap, n))
    accs = correct[samples].mean(axis=1)
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return correct.mean(), lo, hi


def format_pvalue(value):
    if value < 1e-4:
        return f"{value:.2e}"
    return f"{value:.4f}"


def build_markdown(calm_acc, calm_ci, rows, seed):
    lines = [
        "# McNemar Test Results: CALM-Net vs Baselines",
        "",
        f"**Random seed:** {seed}",
        "",
        f"**CALM-Net test accuracy:** {calm_acc:.4f} "
        f"(95% bootstrap CI: [{calm_ci[0]:.4f}, {calm_ci[1]:.4f}])",
        "",
        "| Baseline | b (CALM-Net wrong only) | c (baseline wrong only) | "
        "McNemar statistic | raw p-value | Holm-adjusted p-value | "
        "significant at alpha=0.05? |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['baseline']} | {row['b']} | {row['c']} | "
            f"{row['statistic']:.4f} | {format_pvalue(row['raw_p'])} | "
            f"{format_pvalue(row['adj_p'])} | {row['significant']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-dims", type=int, default=6, choices=[3, 6])
    parser.add_argument(
        "--val-subsample-mode",
        type=str,
        default="fps",
        choices=["random", "fps", "rand_crop"],
    )
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    os.environ.setdefault("NCCL_DEBUG", "WARN")
    dist.init()

    set_global_seed(args.seed)

    torch.backends.cudnn.benchmark = True
    torch.cuda.set_device(dist.local_rank())

    if dist.local_rank() != 0:
        return

    prediction_frames = {}
    for display_name, config_slug, checkpoint_rel in ALL_MODELS:
        file_slug = "calm_net" if display_name == "CALM-Net" else config_slug
        df = save_or_load_predictions(
            display_name=display_name,
            file_slug=file_slug,
            config_slug=config_slug,
            checkpoint_rel=checkpoint_rel,
            load_dims=args.load_dims,
            val_subsample_mode=args.val_subsample_mode,
            seed=args.seed,
            force_rerun=args.force_rerun,
        )
        prediction_frames[file_slug] = df

    assert_aligned_pair_order(prediction_frames)

    calm_df = prediction_frames["calm_net"]
    calm_acc, ci_lo, ci_hi = bootstrap_accuracy(
        calm_df, n_bootstrap=args.n_bootstrap, seed=args.seed
    )

    rows = []
    raw_ps = []
    for baseline_name, slug, _ in BASELINES:
        table, b, c = build_contingency(calm_df, prediction_frames[slug])
        statistic, raw_p, exact = run_mcnemar(table, b, c)
        rows.append(
            {
                "baseline": baseline_name,
                "b": b,
                "c": c,
                "statistic": float(statistic),
                "raw_p": float(raw_p),
                "exact": exact,
            }
        )
        raw_ps.append(float(raw_p))

    adjusted = holm_bonferroni(np.array(raw_ps))
    for row, adj_p in zip(rows, adjusted):
        row["adj_p"] = float(adj_p)
        row["significant"] = "Yes" if adj_p < 0.05 else "No"

    markdown = build_markdown(calm_acc, (ci_lo, ci_hi), rows, seed=args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "mcnemar_results.md"
    out_path.write_text(markdown)

    print("\n" + markdown)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
