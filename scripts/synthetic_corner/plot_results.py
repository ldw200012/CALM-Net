"""Task A plots: planarity / surface_variation against range and beam resolution.

Usage:
    export CUDA_VISIBLE_DEVICES=3
    python scripts/synthetic_corner/plot_results.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "synthetic_corner"

# (column, label) pairs for the two neighbourhood definitions
NEIGHBORHOODS = {
    "knn": ("planarity", "surface_variation", "k-NN (k=10)"),
    "radius": ("radius_planarity", "radius_surface_variation", "fixed metric radius"),
}
STYLE = {"raycast": dict(ls="-", marker="o"), "uniform": dict(ls="--", marker="s")}
BEAM_COLORS = {16: "tab:red", 32: "tab:green", 64: "tab:blue"}


def _mean_curves(df: pd.DataFrame, value_col: str, index: list[str]) -> pd.DataFrame:
    return (
        df.groupby(index, dropna=False)[value_col]
        .mean()
        .reset_index()
        .sort_values(index)
    )


def plot_vs_range(df: pd.DataFrame, value_col: str, title: str, out_path: Path) -> None:
    thetas = sorted(df.theta_deg.unique())
    fig, axes = plt.subplots(1, len(thetas), figsize=(5 * len(thetas), 4.2), sharey=True)
    axes = [axes] if len(thetas) == 1 else list(axes)

    for ax, theta in zip(axes, thetas):
        sub = df[df.theta_deg == theta]
        curves = _mean_curves(sub, value_col, ["sampling_type", "beams", "range_m"])
        for (stype, beams), grp in curves.groupby(["sampling_type", "beams"]):
            ax.plot(
                grp.range_m,
                grp[value_col],
                color=BEAM_COLORS.get(beams, "k"),
                label=f"{stype}, {beams}-beam",
                alpha=0.9,
                **STYLE[stype],
            )
        ax.set_title(f"dihedral angle = {theta:g} deg")
        ax.set_xlabel("range (m)")
        ax.set_xscale("log")
        ax.set_xticks(sorted(sub.range_m.unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(value_col)
    axes[-1].legend(fontsize=7, ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_vs_resolution(df: pd.DataFrame, value_col: str, title: str, out_path: Path) -> None:
    """Same data, but the beam resolution on the x axis and range as the colour."""
    thetas = sorted(df.theta_deg.unique())
    ranges = sorted(df.range_m.unique())
    cmap = plt.get_cmap("viridis")
    colors = {r: cmap(i / max(len(ranges) - 1, 1)) for i, r in enumerate(ranges)}

    fig, axes = plt.subplots(1, len(thetas), figsize=(5 * len(thetas), 4.2), sharey=True)
    axes = [axes] if len(thetas) == 1 else list(axes)
    for ax, theta in zip(axes, thetas):
        sub = df[df.theta_deg == theta]
        curves = _mean_curves(sub, value_col, ["sampling_type", "range_m", "beams"])
        for (stype, rng), grp in curves.groupby(["sampling_type", "range_m"]):
            ax.plot(
                grp.beams,
                grp[value_col],
                color=colors[rng],
                label=f"{stype}, r={rng:g} m",
                alpha=0.9,
                **STYLE[stype],
            )
        ax.set_title(f"dihedral angle = {theta:g} deg")
        ax.set_xlabel("beam configuration (elevation resolution)")
        ax.set_xticks(sorted(sub.beams.unique()))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(value_col)
    axes[-1].legend(fontsize=7, ncol=2)
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=RESULTS_DIR / "raw_results.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    out = args.output_dir

    # Required figures use the fixed-radius neighbourhood as the main panel and
    # the k-NN neighbourhood (paper eq. (1)-(3)) as the companion file.
    for tag, (plan_col, sv_col, label) in NEIGHBORHOODS.items():
        suffix = "" if tag == "radius" else "_knn"
        plot_vs_range(
            df, plan_col, f"planarity vs range, {label}", out / f"planarity_vs_range{suffix}.png"
        )
        plot_vs_resolution(
            df,
            plan_col,
            f"planarity vs beam resolution, {label}",
            out / f"planarity_vs_resolution{suffix}.png",
        )
        plot_vs_range(
            df,
            sv_col,
            f"surface_variation vs range, {label}",
            out / f"surface_variation_vs_range{suffix}.png",
        )
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
