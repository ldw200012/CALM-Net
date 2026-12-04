#!/usr/bin/env python3
"""Figures for the revision from revision/results/v3/tables/numbers.json.
  python tools/revision_figures.py   (inside docker)
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]; T = REPO / "revision/results/v3/tables"; F = REPO / "revision/results/v3/figs"; F.mkdir(parents=True, exist_ok=True)
NUM = json.load(open(T / "numbers.json"))
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "font.family": "DejaVu Sans"})


def density():
    d = NUM.get("density", {})
    if not d: return
    ns = sorted(int(k) for k in d); fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    series = [("calm_pre", "CALM-Net (full-cloud eigenvalues)", "C0", "o-", False), ("calm_re", "CALM-Net (eigenvalues recomputed at $N$)", "C0", "s--", True),
              ("calm_re_ko", "CALM-Net, CurvEmbed zeroed", "C3", "D:", True), ("dgcnn", "DGCNN", "C1", "^-", False), ("pt", "Point Transformer", "C2", "v-", False)]
    for key, lab, col, st, open_ in series:
        xs = [n for n in ns if key in d[str(n)] and not (key in ("calm_re", "calm_re_ko") and n > 128)]; ys = [100 * d[str(n)][key] for n in xs]
        if xs: ax[0].plot(xs, ys, st, color=col, label=lab, ms=4, mfc="white" if open_ else col)
    ax[0].axvline(128, color="k", lw=.6, ls="--"); ax[0].set_xlabel("input points per observation $N$"); ax[0].set_ylabel("pairwise accuracy (%)"); ax[0].legend(fontsize=6.5); ax[0].set_xticks(ns)
    for key, lab, col, st in [("calm_pre", "full-cloud eigenvalues", "C0", "o-"), ("calm_re", "eigenvalues recomputed at $N$", "C0", "s--")]:
        xs = [n for n in ns if f"gap_{key}_seeds_mean" in d[str(n)]]
        if xs:
            g = [100 * d[str(n)][f"gap_{key}_seeds_mean"] for n in xs]; e = [100 * d[str(n)][f"gap_{key}_seeds_std"] for n in xs]
            ax[1].errorbar(xs, g, yerr=e, fmt=st, color=col, capsize=3, label=f"{lab} (mean $\\pm$ std over seeds)", ms=4, mfc="white" if key == "calm_re" else col)
    ax[1].axhline(0, color="k", lw=.6); ax[1].axvline(128, color="k", lw=.6, ls="--"); ax[1].set_xlabel("input points per observation $N$"); ax[1].set_ylabel("CALM-Net $-$ DGCNN (pp)"); ax[1].legend(); ax[1].set_xticks(ns)
    fig.tight_layout(); fig.savefig(F / "density_sweep.pdf"); fig.savefig(F / "density_sweep.png", dpi=200)


def range_fig():
    dd = NUM.get("descriptor_drift"); st = NUM.get("strata")
    if not dd or not st: return
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    b = pd.DataFrame(dd["bins"]); x = np.arange(5); lab = [f"{r.lo:.1f}–{r.hi:.1f}" for r in b.itertuples()]
    ax[0].bar(x, b.dP_mean, yerr=b.dP_se, color="C0", capsize=3); ax[0].set_xticks(x); ax[0].set_xticklabels(lab, rotation=30, fontsize=7)
    ax[0].set_xlabel("sensor-to-object range (m), quintiles"); ax[0].set_ylabel("$\\Delta$ planarity vs. densest obs."); ax[0].axhline(0, color="k", lw=.6)
    ax[0].set_title(f"corner planarity drift (n={dd['n_nonref']})", fontsize=8)
    for a, var, xl in [(ax[1], "range_max", "max. range in pair (m), quintiles"), (ax[2], "npts_mean", "mean points in pair, quintiles")]:
        rows = pd.DataFrame(st[var]["bins"]); lab = [f"{r.lo:.0f}–{r.hi:.0f}" for r in rows.itertuples()]
        a.bar(x, rows.gap_seeds_mean, yerr=rows.gap_seeds_std, color="C0", capsize=3, alpha=.85)
        for i, r in rows.iterrows():
            if r.p_holm < 0.05: a.text(i, r.gap_seeds_mean + r.gap_seeds_std + 0.05, "*", ha="center", fontsize=10)
        a.axhline(0, color="k", lw=.6); a.set_xticks(x); a.set_xticklabels(lab, rotation=30, fontsize=7); a.set_xlabel(xl); a.set_ylabel("CALM-Net $-$ DGCNN (pp)")
        a.set_title(f"Spearman $\\rho$={st[var]['spearman_rho']:.3f}, p={st[var]['spearman_p']:.1e}", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "true_range_analysis.pdf"); fig.savefig(F / "true_range_analysis.png", dpi=200)


if __name__ == "__main__":
    density(); range_fig(); print("figures written to", F)
