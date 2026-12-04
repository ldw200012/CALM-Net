"""Task B step 6-7: pairwise accuracy per range / density bin, and the summary.

Uses the cached per-pair predictions of the already trained checkpoints
(threshold 0.5 on the sigmoid of the RTMM logit, exactly as in
``mmdet3d/datasets/reidentification_base.py``). No retraining and no change to
the matching head; if a prediction CSV is missing, this script prints the
command that regenerates it on GPU 3 instead of silently doing something else.

Usage:
    export CUDA_VISIBLE_DEVICES=3
    python scripts/range_analysis/accuracy_by_bin.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gpu_utils import log_gpu_state, pin_gpu3  # noqa: E402

pin_gpu3()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from range_analysis.extract_metadata import parse_pair_id  # noqa: E402

PRED_DIR = REPO_ROOT / "outputs" / "test_predictions"
RESULTS_DIR = REPO_ROOT / "results" / "range_analysis"
N_BINS = 5
THRESHOLD = 0.5

REGEN_HINT = (
    "CUDA_VISIBLE_DEVICES=3 torchpack dist-run -v -np 1 "
    "python tools/run_mcnemar_analysis.py   # inside the docker image"
)


def load_predictions(pred_dir: Path, models: list[str]) -> pd.DataFrame:
    frames = []
    for model in models:
        path = pred_dir / f"{model}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; regenerate with:\n  {REGEN_HINT}")
        df = pd.read_csv(path)
        df["model"] = model
        df["correct"] = (
            (df.predicted_prob >= THRESHOLD).astype(int) == df.ground_truth_label
        ).astype(int)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def pair_geometry(pair_ids: pd.Series, obs: pd.DataFrame) -> pd.DataFrame:
    """Attach per-pair range / density from the two constituent observations."""
    lut = obs.set_index(["object_token", "frame"])
    cols = ["num_points", "est_range_m", "point_spacing_m", "planarity", "radius_planarity"]
    rows = []
    for pid in pair_ids:
        (t1, f1), (t2, f2) = parse_pair_id(pid)
        try:
            a, b = lut.loc[(t1, f1)], lut.loc[(t2, f2)]
        except KeyError:
            rows.append({"pair_id": pid})
            continue
        row = {"pair_id": pid}
        for c in cols:
            va, vb = float(a[c]), float(b[c])
            row[f"{c}_min"] = min(va, vb)
            row[f"{c}_max"] = max(va, vb)
            row[f"{c}_mean"] = 0.5 * (va + vb)
        rows.append(row)
    return pd.DataFrame(rows)


def quantile_bins(values: np.ndarray, n_bins: int) -> tuple[np.ndarray, list[str]]:
    finite = values[np.isfinite(values)]
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(values, edges[1:-1]), 0, len(edges) - 2)
    idx = np.where(np.isfinite(values), idx, -1)
    labels = [f"Q{i + 1} [{edges[i]:.3g}, {edges[i + 1]:.3g}]" for i in range(len(edges) - 1)]
    return idx, labels


def accuracy_by_bin(
    preds: pd.DataFrame, geom: pd.DataFrame, bin_col: str, models: list[str], n_bins: int
) -> pd.DataFrame:
    merged = preds.merge(geom, on="pair_id", how="left")
    idx, labels = quantile_bins(merged[bin_col].to_numpy(float), n_bins)
    merged["bin_idx"] = idx

    rows = []
    for b, label in enumerate(labels):
        sub = merged[merged.bin_idx == b]
        if sub.empty:
            continue
        row = {
            "bin_variable": bin_col,
            "bin": label,
            "bin_index": b + 1,
            "n_pairs": int(len(sub) / max(len(models), 1)),
            "median_bin_value": float(sub[bin_col].median()),
            "positive_fraction": float(sub[sub.model == models[0]].ground_truth_label.mean()),
        }
        accs = {}
        for model in models:
            m = sub[sub.model == model]
            accs[model] = float(m.correct.mean()) if len(m) else np.nan
            row[f"acc_{model}"] = accs[model]
        if len(models) == 2:
            row["acc_gap"] = accs[models[0]] - accs[models[1]]
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> list[str]:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("n/a" if not np.isfinite(v) else float_fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write_summary(
    out_md: Path,
    bin_tables: dict[str, pd.DataFrame],
    trends: pd.DataFrame | None,
    synth_summary: Path,
    models: list[str],
) -> None:
    lines = [
        "# Task B - Range-stratified analysis on the nuScenes-derived Re-ID test set",
        "",
        "Numbers only; no interpretation (to be written by the authors).",
        "",
        "Conventions: pairwise decision = sigmoid(RTMM logit) >= 0.5 (unchanged), "
        "predictions taken from the existing trained checkpoints without retraining. "
        "`est_range_m` is inferred from the measured median nearest-neighbour spacing "
        "(see `scripts/range_analysis/extract_metadata.py`), because the preprocessing "
        "stores object-centric clouds and no sensor-to-object range. Corner regions are "
        "an approximation (AABB vertex best supported by observed points), not a rigorous "
        "corner detector.",
        "",
        "## 1. Corner-region descriptor change with range (real data)",
        "",
        "delta_* is measured against the densest (nearest) observation of the same instance.",
        "",
    ]
    if trends is not None:
        lines += md_table(trends)
    else:
        lines.append("_delta_trend_by_range_bin.csv not found; run build_curves.py first._")

    lines += [
        "",
        "## 2. Cross-check against Task A (synthetic)",
        "",
        f"Synthetic per-configuration numbers: `{synth_summary.relative_to(REPO_ROOT)}`. "
        "Sign of the range trend, both measured as (largest range bin - smallest range bin):",
        "",
    ]
    lines += _cross_check_rows(trends, synth_summary)

    for sub_idx, (bin_col, table) in enumerate(bin_tables.items()):
        lines += [
            "",
            f"## 3{chr(ord('a') + sub_idx)}. Pairwise accuracy by {bin_col} quantile bin",
            "",
            f"Models: {', '.join(models)}"
            + (f"; `acc_gap` = acc_{models[0]} - acc_{models[1]}." if len(models) == 2 else "."),
            "",
        ]
        lines += md_table(table)

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")


def _cross_check_rows(trends: pd.DataFrame | None, synth_summary: Path) -> list[str]:
    lines = [
        "| source | metric | value at smallest range bin | value at largest range bin | delta |",
        "|---|---|---|---|---|",
    ]
    synth_csv = synth_summary.parent / "raw_results.csv"
    if synth_csv.exists():
        s = pd.read_csv(synth_csv)
        s = s[s.sampling_type == "raycast"]
        for col in ("planarity", "radius_planarity", "radius_surface_variation"):
            g = s.groupby("range_m")[col].mean().dropna()
            if len(g) >= 2:
                lo, hi = g.iloc[0], g.iloc[-1]
                lines.append(
                    f"| Task A (raycast, mean over theta/beams) | {col} | {lo:.4f} | {hi:.4f} | "
                    f"{hi - lo:+.4f} |"
                )
    if trends is not None and len(trends) >= 2:
        for col in [c for c in trends.columns if c.startswith("mean_delta_")]:
            lo, hi = trends[col].iloc[0], trends[col].iloc[-1]
            lines.append(
                f"| Task B (test set, vs densest observation) | {col} | {lo:.4f} | {hi:.4f} | "
                f"{hi - lo:+.4f} |"
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--models", type=str, default="calm_net,dgcnn")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--n-bins", type=int, default=N_BINS)
    parser.add_argument(
        "--bin-variables", type=str, default="num_points_min,est_range_m_max,num_points_mean"
    )
    args = parser.parse_args()

    models = [m for m in args.models.split(",") if m.strip()]
    bin_vars = [b for b in args.bin_variables.split(",") if b.strip()]
    gpu_log = args.output_dir / "gpu_log.txt"
    log_gpu_state(gpu_log, "task B accuracy_by_bin start", torch_check=True)

    try:
        preds = load_predictions(args.predictions_dir, models)
        obs = pd.read_csv(args.output_dir / "observation_metadata.csv")
        geom = pair_geometry(preds[preds.model == models[0]].pair_id, obs)
        missing = geom.num_points_min.isna().sum() if "num_points_min" in geom else len(geom)
        print(f"{len(geom)} pairs, {missing} without geometry")

        tables = {}
        for bin_col in bin_vars:
            table = accuracy_by_bin(preds, geom, bin_col, models, args.n_bins)
            tables[bin_col] = table
            print(f"\n== {bin_col} ==\n{table.to_string(index=False)}")

        combined = pd.concat(tables.values(), ignore_index=True)
        out_csv = args.output_dir / "accuracy_gap_by_bin.csv"
        combined.to_csv(out_csv, index=False)
        print(f"\nwrote {out_csv}")

        trend_path = args.output_dir / "delta_trend_by_range_bin.csv"
        trends = pd.read_csv(trend_path) if trend_path.exists() else None
        write_summary(
            args.output_dir / "summary.md",
            tables,
            trends,
            REPO_ROOT / "results" / "synthetic_corner" / "summary.md",
            models,
        )
        print(f"wrote {args.output_dir / 'summary.md'}")
    finally:
        log_gpu_state(gpu_log, "task B accuracy_by_bin end")


if __name__ == "__main__":
    main()
