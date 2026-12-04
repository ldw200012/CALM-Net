#!/usr/bin/env python3
"""Bootstrap 95% CIs for test-set metrics using McNemar prediction files."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = REPO_ROOT / "outputs" / "test_predictions"
RESULTS_DIR = REPO_ROOT / "results"

DEFAULT_SEED = 66
N_BOOTSTRAP = 2000
NUM_CLASSES = 10
VAL_SUBSAMPLE_MODE = "fps"

IDX_TO_NAME = {
    0: "car",
    1: "truck",
    3: "bus",
    4: "trailer",
    6: "motorcycle",
    8: "pedestrian",
}

# Display name -> prediction CSV stem under outputs/test_predictions/
MODELS = {
    "PointNet": "pointnet",
    "PointNeXt": "pointnext",
    "DGCNN": "dgcnn",
    "DeepGCN": "deepgcn",
    "Point-Tr": "pointtransformer",
    "DGCNN (ED)": "dgcnn_ed",
    "Point-Tr (ED)": "pointtransformer_ed",
    "DualReID": "mpfan",
    "DualReID (6C)": "mpfan_6c",
    "DualReID (ED)": "calm_net",
    "DualReID (norm_geo)": "mpfan_norm_geo",
    "DualReID (posenc)": "mpfan_posenc",
    "DualReID (raw_xyz)": "mpfan_posenc_raw",
    "DualReID (surf_normal)": "mpfan_surf_normal",
}

# slug -> (checkpoint path under runs/, load_dims, config slug, optional backbone override)
# When backbone override is None, the testing_* config's backbone settings are kept
# (needed for CurvEmbed modes like norm_geo / posenc / raw_xyz).
MODEL_SPECS = {
    "pointnet": ("260623_072109_pointnet/best_val_match_acc_epoch_1970", 3, "pointnet", None),
    "pointnext": ("260710_073205_pointnext/best_val_match_acc_epoch_1880", 3, "pointnext", None),
    "dgcnn": ("260629_115119_dgcnn/best_val_match_acc_epoch_1930", 3, "dgcnn", None),
    "deepgcn": ("260710_073225_deepgcn/best_val_match_acc_epoch_1900", 3, "deepgcn", None),
    "pointtransformer": (
        "260710_073242_pointtransformer/best_val_match_acc_epoch_1990",
        3,
        "pointtransformer",
        None,
    ),
    "dgcnn_ed": ("260713_015747_dgcnn_ed/best_val_match_acc_epoch_1960", 6, "dgcnn_ed", None),
    "pointtransformer_ed": (
        "260713_022846_pointtransformer_ed/best_val_match_acc_epoch_1980",
        6,
        "pointtransformer_ed",
        None,
    ),
    "mpfan": (
        "260629_115217_mpfan (DualReID)/best_val_match_acc_epoch_1960",
        6,
        "mpfan",
        "DualReID",
    ),
    "mpfan_6c": (
        "260708_010508_mpfan (DualReID6C)/best_val_match_acc_epoch_1890",
        6,
        "mpfan",
        "DualReID_6C",
    ),
    "calm_net": (
        "260708_011025_mpfan (ED_DualReID)/best_val_match_acc_epoch_1960",
        6,
        "mpfan",
        "ED_DualReID",
    ),
    "mpfan_norm_geo": (
        "260830_095112_mpfan_norm_geo/best_val_match_acc_epoch_1930",
        6,
        "mpfan_norm_geo",
        None,
    ),
    "mpfan_posenc": (
        "260830_095115_mpfan_posenc/best_val_match_acc_epoch_1910",
        6,
        "mpfan_posenc",
        None,
    ),
    "mpfan_posenc_raw": (
        "260830_095518_mpfan_posenc_raw/best_val_match_acc_epoch_1920",
        6,
        "mpfan_posenc_raw",
        None,
    ),
    "mpfan_surf_normal": (
        "260907_020231_mpfan_surf_normal/best_val_match_acc_epoch_1940",
        6,
        "mpfan_surf_normal",
        None,
    ),
}


def find_val_pairs_file():
    candidates = sorted((REPO_ROOT / "runs" / "run").glob("val_pairs_*.txt"))
    for path in reversed(candidates):
        if sum(1 for _ in open(path)) == 26666:
            return path
    raise FileNotFoundError("No val_pairs file with 26666 lines found under runs/run/")


def parse_val_pairs(path):
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "POS":
                tok, o1, o2 = parts[1], parts[2], parts[4]
                cls = int(parts[6].split(":")[1])
                pair_id = f"POS_{tok}_{o1}_{o2}"
                rows.append(
                    dict(pair_id=pair_id, cls1=cls, cls2=cls, is_fp=False)
                )
            elif parts[0] == "NEG":
                tok1, o1, tok2, o2 = parts[1], parts[2], parts[4], parts[5]
                cls1 = int(parts[7].split(":")[1])
                cls2 = int(parts[8].split(":")[1])
                pair_id = f"NEG_{tok1}_{o1}_{tok2}_{o2}"
                is_fp = max(cls1, cls2) >= NUM_CLASSES
                rows.append(
                    dict(pair_id=pair_id, cls1=cls1, cls2=cls2, is_fp=is_fp)
                )
    meta = pd.DataFrame(rows)
    if len(meta) != 26666:
        raise RuntimeError(f"Expected 26666 pair metadata rows, got {len(meta)}")
    return meta


def load_predictions_with_meta(slug, meta):
    pred_path = PRED_DIR / f"{slug}.csv"
    preds = pd.read_csv(pred_path)
    if len(preds) != len(meta):
        raise RuntimeError(f"{slug}: expected {len(meta)} predictions, got {len(preds)}")
    if not preds["pair_id"].tolist() == meta["pair_id"].tolist():
        raise AssertionError(f"{slug}: pair_id ordering does not match val_pairs export")
    return preds.assign(cls1=meta["cls1"].values, cls2=meta["cls2"].values, is_fp=meta["is_fp"].values)


def ensure_predictions(slugs, seed, force_rerun=False):
    missing = [
        slug
        for slug in slugs
        if force_rerun or not (PRED_DIR / f"{slug}.csv").exists()
    ]
    if not missing:
        return

    from torchpack import distributed as dist

    from tools.run_mcnemar_analysis import run_model_inference

    os.environ.setdefault("NCCL_DEBUG", "WARN")
    dist.init()
    if dist.local_rank() != 0:
        return

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for slug in missing:
        if slug not in MODEL_SPECS:
            raise KeyError(f"No checkpoint spec for slug: {slug}")
        checkpoint_rel, load_dims, config_slug, backbone_type = MODEL_SPECS[slug]
        out_csv = PRED_DIR / f"{slug}.csv"
        out_parquet = PRED_DIR / f"{slug}.parquet"
        cfg_path = (
            REPO_ROOT
            / "configs_reid"
            / "reid_nuscenes_pts"
            / "testing"
            / f"testing_{config_slug}.py"
        )
        print(f"[infer] {slug} -> {out_csv}")
        t0 = time.time()
        df = run_model_inference(
            cfg_path=str(cfg_path),
            checkpoint_rel=checkpoint_rel,
            load_dims=load_dims,
            val_subsample_mode=VAL_SUBSAMPLE_MODE,
            seed=seed,
            backbone_type=backbone_type,
        )
        df.to_csv(out_csv, index=False)
        try:
            df.to_parquet(out_parquet, index=False)
        except ImportError:
            print(f"  (skipping parquet for {slug}: pyarrow/fastparquet not installed)")
        print(f"  saved {len(df)} rows in {time.time() - t0:.1f}s")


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

    return f1_pos, f1_neg


def compute_metrics(pred, gt, cls1, cls2, is_fp):
    metrics = {}
    metrics["acc_mean"] = (pred == gt).mean()

    f1_pos, f1_neg = f1_pos_neg(pred, gt)
    metrics["f1_pos"] = f1_pos
    metrics["f1_neg"] = f1_neg

    for idx, name in IDX_TO_NAME.items():
        mask = (cls1 == idx) | (cls2 == idx)
        metrics[f"acc_{name}"] = (pred[mask] == gt[mask]).mean() if mask.any() else np.nan

    fp_mask = is_fp
    metrics["acc_fp"] = (pred[fp_mask] == gt[fp_mask]).mean() if fp_mask.any() else np.nan
    return metrics


def bootstrap_metrics(pred, gt, cls1, cls2, is_fp, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    n = len(pred)
    indices = rng.integers(0, n, size=(n_bootstrap, n))

    metric_names = (
        ["acc_mean", "f1_pos", "f1_neg", "acc_fp"]
        + [f"acc_{name}" for name in IDX_TO_NAME.values()]
    )
    samples = {name: [] for name in metric_names}

    for boot_idx in indices:
        m = compute_metrics(
            pred[boot_idx], gt[boot_idx], cls1[boot_idx], cls2[boot_idx], is_fp[boot_idx]
        )
        for name in metric_names:
            samples[name].append(m[name])

    point = compute_metrics(pred, gt, cls1, cls2, is_fp)
    ci = {}
    for name in metric_names:
        arr = np.array(samples[name])
        ci[name] = (
            point[name],
            np.percentile(arr, 2.5),
            np.percentile(arr, 97.5),
        )
    return ci


def fmt_metric(value, lo, hi):
    if np.isnan(value):
        return "—"
    return f"{value:.6f} [{lo:.6f}, {hi:.6f}]"


def build_table(all_results, seed, n_bootstrap):
    headers = [
        "Model",
        "Subsampling",
        "Acc (Mean)",
        "Acc (Car)",
        "Acc (Truck)",
        "Acc (Bus)",
        "Acc (Trailer)",
        "Acc (Motorcycle)",
        "Acc (Pedestrian)",
        "Acc (FP)",
        "F1 Positive",
        "F1 Negative",
    ]
    lines = [
        "# Test-Set Metrics with 95% Bootstrap CIs",
        "",
        f"**Setup:** FPS subsampling, random seed {seed}, "
        f"{n_bootstrap} bootstrap resamples (3D xyz for standard backbones, "
        f"6D xyz+eigen for ED / DualReID variants). "
        "Predictions and pair ordering match the McNemar analysis.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    col_keys = [
        "acc_mean",
        "acc_car",
        "acc_truck",
        "acc_bus",
        "acc_trailer",
        "acc_motorcycle",
        "acc_pedestrian",
        "acc_fp",
        "f1_pos",
        "f1_neg",
    ]

    for display_name, slug in MODELS.items():
        ci = all_results[display_name]
        cells = [display_name, "FPS"]
        for key in col_keys:
            val, lo, hi = ci[key]
            cells.append(fmt_metric(val, lo, hi))
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "runs" / "acuracy_table_compact_bootstrap.md",
    )
    parser.add_argument(
        "--force-inference",
        action="store_true",
        help="Re-run inference even if prediction CSVs already exist",
    )
    args = parser.parse_args()

    slugs = list(dict.fromkeys(MODELS.values()))
    ensure_predictions(slugs, seed=args.seed, force_rerun=args.force_inference)

    meta = parse_val_pairs(find_val_pairs_file())
    all_results = {}

    for display_name, slug in MODELS.items():
        df = load_predictions_with_meta(slug, meta)

        pred = df["predicted_label"].values.astype(int)
        gt = df["ground_truth_label"].values.astype(int)
        cls1 = df["cls1"].values.astype(int)
        cls2 = df["cls2"].values.astype(int)
        is_fp = df["is_fp"].values.astype(bool)

        all_results[display_name] = bootstrap_metrics(
            pred, gt, cls1, cls2, is_fp, args.n_bootstrap, args.seed
        )
        acc = all_results[display_name]["acc_mean"]
        print(
            f"{display_name}: acc={acc[0]:.4f} "
            f"CI=[{acc[1]:.4f}, {acc[2]:.4f}]"
        )

    markdown = build_table(all_results, args.seed, args.n_bootstrap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown)
    print(f"\nSaved table to {args.output}")


if __name__ == "__main__":
    main()
