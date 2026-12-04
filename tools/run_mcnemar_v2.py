#!/usr/bin/env python3
"""McNemar's test v2: new CALM-Net (ED_DualReID_Strong) vs plain backbone baselines.

Reuses the inference / statistics helpers of ``tools/run_mcnemar_analysis.py`` but
with the revision checkpoints and the v2 output directory.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchpack import distributed as dist

from tools.run_mcnemar_analysis import (
    DEFAULT_SEED,
    assert_aligned_pair_order,
    bootstrap_accuracy,
    build_contingency,
    build_markdown,
    holm_bonferroni,
    run_model_inference,
    set_global_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "revision" / "results" / "v2-newCALMNet" / "mcnemar_test"
PRED_DIR = OUT_DIR / "test_predictions"

# (display name, file slug, testing config slug, run dir relative to repo root, load_dims)
# load_dims matches each run's training config: baselines use xyz only, CALM-Net xyz + eigenvalues.
BASELINES = [
    ("PointNet", "pointnet", "pointnet", "runs/seed_66_260623_072109_pointnet", 3),
    ("PointNeXt", "pointnext", "pointnext", "runs/seed_66_260710_073205_pointnext", 3),
    ("DGCNN", "dgcnn", "dgcnn", "revision/runs/revision66_260629_115119_dgcnn", 3),
    ("DeepGCN", "deepgcn", "deepgcn", "runs/seed_66_260710_073225_deepgcn", 3),
    ("Point Transformer", "pointtransformer", "pointtransformer",
     "revision/runs/revision66_260710_073242_pointtransformer", 3),
]
CALM_NET = ("CALM-Net", "calm_net", "mpfan", "revision/runs/revision66_261008_015120_mpfan", 6)
ALL_MODELS = BASELINES + [CALM_NET]


def run_mcnemar(table, b, c):
    """Same test as statsmodels' ``mcnemar(table, exact=b+c<25, correction=True)``.

    Implemented with scipy because statsmodels is not installed in the docker image.
    """
    from scipy.stats import binom, chi2

    exact = (b + c) < 25
    if exact:
        statistic = min(b, c)
        pvalue = min(1.0, 2 * binom.cdf(statistic, b + c, 0.5))
    else:
        statistic = (abs(b - c) - 1) ** 2 / (b + c)
        pvalue = chi2.sf(statistic, 1)
    return statistic, pvalue, exact


def find_best_checkpoint(run_dir):
    ckpts = sorted((REPO_ROOT / run_dir).glob("best_val_match_acc_epoch_*.pth"))
    if len(ckpts) != 1:
        raise RuntimeError(f"Expected one best checkpoint in {run_dir}, found {ckpts}")
    return ckpts[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-subsample-mode", default="fps", choices=["random", "fps", "rand_crop"])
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

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    frames, used_ckpts = {}, {}
    for display_name, slug, config_slug, run_dir, load_dims in ALL_MODELS:
        ckpt = find_best_checkpoint(run_dir)
        used_ckpts[display_name] = str(ckpt.relative_to(REPO_ROOT))
        out_csv = PRED_DIR / f"{slug}.csv"
        if out_csv.exists() and not args.force_rerun:
            print(f"[reuse] {display_name}: {out_csv}")
            frames[slug] = pd.read_csv(out_csv)
            continue

        print(f"[infer] {display_name} <- {used_ckpts[display_name]}")
        t0 = time.time()
        cfg_path = REPO_ROOT / "configs_reid" / "reid_nuscenes_pts" / "testing" / f"testing_{config_slug}.py"
        df = run_model_inference(
            cfg_path=str(cfg_path),
            checkpoint_rel=str(ckpt.relative_to(REPO_ROOT).with_suffix("")),
            load_dims=load_dims,
            val_subsample_mode=args.val_subsample_mode,
            seed=args.seed,
            runs_root=".",
        )
        df.to_csv(out_csv, index=False)
        try:
            df.to_parquet(PRED_DIR / f"{slug}.parquet", index=False)
        except ImportError:
            pass  # no parquet engine in the container; the CSV is the canonical copy
        acc = (df["predicted_label"] == df["ground_truth_label"]).mean()
        print(f"  {display_name}: acc={acc:.4f}, {len(df)} pairs, {time.time() - t0:.1f}s")
        frames[slug] = df

    assert_aligned_pair_order(frames)

    calm_df = frames["calm_net"]
    calm_acc, ci_lo, ci_hi = bootstrap_accuracy(calm_df, n_bootstrap=args.n_bootstrap, seed=args.seed)

    rows = []
    for name, slug, _, _, _ in BASELINES:
        table, b, c = build_contingency(calm_df, frames[slug])
        statistic, raw_p, exact = run_mcnemar(table, b, c)
        base_df = frames[slug]
        rows.append({
            "baseline": name,
            "baseline_acc": float((base_df["predicted_label"] == base_df["ground_truth_label"]).mean()),
            "a": int(table[0, 0]), "b": b, "c": c, "d": int(table[1, 1]),
            "statistic": float(statistic), "raw_p": float(raw_p), "exact": bool(exact),
        })
    for row, adj_p in zip(rows, holm_bonferroni(np.array([r["raw_p"] for r in rows]))):
        row["adj_p"] = float(adj_p)
        row["significant"] = "Yes" if adj_p < 0.05 else "No"

    markdown = build_markdown(calm_acc, (ci_lo, ci_hi), rows, seed=args.seed)
    markdown += (
        f"\n**Input subsampling:** {args.val_subsample_mode} (all models); load_dims=3 (xyz) for baselines, 6 (xyz + eigenvalues) for CALM-Net\n\n"
        "| Model | Test accuracy | Checkpoint |\n| --- | ---: | --- |\n"
        + "".join(f"| {r['baseline']} | {r['baseline_acc']:.4f} | `{used_ckpts[r['baseline']]}` |\n" for r in rows)
        + f"| CALM-Net | {calm_acc:.4f} | `{used_ckpts['CALM-Net']}` |\n"
    )
    (OUT_DIR / "mcnemar_results.md").write_text(markdown)
    (OUT_DIR / "mcnemar_results.json").write_text(json.dumps({
        "seed": args.seed,
        "val_subsample_mode": args.val_subsample_mode,
        "load_dims": {m[0]: m[4] for m in ALL_MODELS},
        "calm_net_acc": float(calm_acc),
        "calm_net_ci95": [float(ci_lo), float(ci_hi)],
        "checkpoints": used_ckpts,
        "comparisons": rows,
    }, indent=2))

    print("\n" + markdown)
    print(f"\nSaved results to {OUT_DIR}")


if __name__ == "__main__":
    main()
