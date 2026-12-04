"""Task B step 2, 4, 5: per-instance range curves and delta_planarity plots.

For every instance the densest observation (largest point count, i.e. the
closest / highest-resolution view) is taken as the reference observation, and
every other observation of that instance is expressed as a deviation from it.

Usage:
    export CUDA_VISIBLE_DEVICES=3
    python scripts/range_analysis/build_curves.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gpu_utils import log_gpu_state, pin_gpu3  # noqa: E402

pin_gpu3()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results" / "range_analysis"

VALUE_COLS = ["planarity", "surface_variation", "radius_planarity", "radius_surface_variation"]


def build_curves(df: pd.DataFrame, include_fp: bool) -> pd.DataFrame:
    if not include_fp:
        df = df[~df.is_fp].copy()

    # reference = densest observation of the instance (nearest / best resolved)
    order = df.sort_values(["instance_id", "num_points"], ascending=[True, False])
    ref = order.groupby("instance_id", as_index=False).first()
    ref_cols = {
        "num_points": "reference_num_points",
        "est_range_m": "reference_est_range_m",
        "point_spacing_m": "reference_point_spacing_m",
        "frame": "reference_frame",
    }
    ref_cols.update({c: f"reference_{c}" for c in VALUE_COLS})
    ref = ref[["instance_id"] + list(ref_cols)].rename(columns=ref_cols)

    out = df.merge(ref, on="instance_id", how="left")
    for c in VALUE_COLS:
        out[f"delta_{c}"] = out[c] - out[f"reference_{c}"]
    out["is_reference"] = out.frame == out.reference_frame
    out["n_obs_for_instance"] = out.groupby("instance_id")["frame"].transform("size")
    out["inv_num_points"] = 1.0 / out.num_points
    out["range_ratio"] = out.est_range_m / out.reference_est_range_m
    return out.sort_values(["instance_id", "est_range_m"]).reset_index(drop=True)


def binned_mean(x: np.ndarray, y: np.ndarray, n_bins: int = 12) -> tuple:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size == 0:
        return np.array([]), np.array([]), np.array([])
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    centers, means, sems = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 5:
            continue
        centers.append(np.median(x[m]))
        means.append(y[m].mean())
        sems.append(y[m].std(ddof=1) / np.sqrt(m.sum()) if m.sum() > 1 else 0.0)
    return np.array(centers), np.array(means), np.array(sems)


def plot_delta(curves: pd.DataFrame, value_col: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    specs = [
        ("est_range_m", "estimated range (m)", True),
        ("inv_num_points", "1 / num_points", False),
    ]
    for ax, (xcol, xlabel, logx) in zip(axes, specs):
        sub = curves[~curves.is_reference]
        x, y = sub[xcol].to_numpy(float), sub[f"delta_{value_col}"].to_numpy(float)
        ax.scatter(x, y, s=3, alpha=0.15, color="tab:gray", label="observations")
        cx, cy, cs = binned_mean(x, y)
        ax.errorbar(cx, cy, yerr=cs, color="tab:red", marker="o", lw=2, label="binned mean +/- SEM")
        ax.axhline(0.0, color="k", lw=0.8, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"delta_{value_col} (vs densest observation)")
        if logx:
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Task B: delta_{value_col} of the corner region, test set")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def trend_table(curves: pd.DataFrame) -> pd.DataFrame:
    """Binned mean delta per value column, on the estimated-range axis."""
    sub = curves[~curves.is_reference]
    x = sub["est_range_m"].to_numpy(float)
    edges = np.quantile(x[np.isfinite(x)], np.linspace(0, 1, 6))
    labels = [f"{edges[i]:.1f}-{edges[i + 1]:.1f} m" for i in range(5)]
    bin_idx = np.clip(np.digitize(x, edges[1:-1]), 0, 4)
    rows = []
    for b in range(5):
        m = bin_idx == b
        row = {"range_bin": labels[b], "n_observations": int(m.sum())}
        row["median_num_points"] = float(np.median(sub.num_points.to_numpy()[m])) if m.any() else np.nan
        for c in VALUE_COLS:
            v = sub[f"delta_{c}"].to_numpy(float)[m]
            v = v[np.isfinite(v)]
            row[f"mean_delta_{c}"] = float(v.mean()) if v.size else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=RESULTS_DIR / "observation_metadata.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--include-fp", action="store_true", help="keep false-positive tracks")
    args = parser.parse_args()

    gpu_log = args.output_dir / "gpu_log.txt"
    log_gpu_state(gpu_log, "task B build_curves start")
    try:
        df = pd.read_csv(args.input)
        curves = build_curves(df, args.include_fp)
        out_csv = args.output_dir / "per_instance_curve.csv"
        curves.to_csv(out_csv, index=False)
        print(f"wrote {len(curves)} rows ({curves.instance_id.nunique()} instances) to {out_csv}")

        plot_delta(curves, "planarity", args.output_dir / "delta_planarity_vs_range.png")
        plot_delta(
            curves,
            "radius_planarity",
            args.output_dir / "delta_planarity_vs_range_fixed_radius.png",
        )
        plot_delta(
            curves,
            "surface_variation",
            args.output_dir / "delta_surface_variation_vs_range.png",
        )

        trends = trend_table(curves)
        trends.to_csv(args.output_dir / "delta_trend_by_range_bin.csv", index=False)
        print(trends.to_string(index=False))
    finally:
        log_gpu_state(gpu_log, "task B build_curves end")


if __name__ == "__main__":
    main()
