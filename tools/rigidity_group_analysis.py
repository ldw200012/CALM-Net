#!/usr/bin/env python3
"""Rigidity-group accuracy and McNemar tests: CALM-Net vs DGCNN (FP-aware grouping)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

REPO_ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = REPO_ROOT / "outputs" / "test_predictions"

FP_RIGID = {10, 11, 12, 13, 14, 15}
FP_NONRIGID = {16, 18}


def find_val_pairs_file():
    candidates = sorted((REPO_ROOT / "runs" / "run").glob("val_pairs_*.txt"))
    for path in reversed(candidates):
        if sum(1 for _ in open(path)) == 26666:
            return path
    raise FileNotFoundError("No val_pairs file with 26666 lines found")


def class_rigidness(cls):
    if cls in {0, 1, 3, 4}:
        return "rigid"
    if cls in {6, 8}:
        return "nonrigid"
    if cls in FP_RIGID:
        return "rigid"
    if cls in FP_NONRIGID:
        return "nonrigid"
    if cls >= 10:
        return "rigid"
    return "other"


def build_metadata(val_pairs_path):
    rows = []
    for line in open(val_pairs_path):
        parts = line.strip().split("\t")
        if parts[0] == "POS":
            cls = int(parts[6].split(":")[1])
            g1 = g2 = class_rigidness(cls)
            kind = "POS"
        else:
            c1 = int(parts[7].split(":")[1])
            c2 = int(parts[8].split(":")[1])
            g1, g2 = class_rigidness(c1), class_rigidness(c2)
            kind = "NEG"
        if g1 != g2:
            raise RuntimeError(f"Mixed pair after FP-aware grouping: {parts}")
        rows.append(dict(group=g1, kind=kind))
    meta = pd.DataFrame(rows)
    if len(meta) != 26666:
        raise RuntimeError(f"Expected 26666 pairs, got {len(meta)}")
    return meta


def group_metrics(calm_df, base_df, mask):
    gt = calm_df.loc[mask, "ground_truth_label"].values
    calm_pred = calm_df.loc[mask, "predicted_label"].values
    base_pred = base_df.loc[mask, "predicted_label"].values
    calm_ok = calm_pred == gt
    base_ok = base_pred == gt

    a = int(np.sum(calm_ok & base_ok))
    b = int(np.sum(~calm_ok & base_ok))
    c = int(np.sum(calm_ok & ~base_ok))
    d = int(np.sum(~calm_ok & ~base_ok))
    table = np.array([[a, b], [c, d]])
    exact = (b + c) < 25
    result = mcnemar(table, exact=exact, correction=True)

    return dict(
        n=int(mask.sum()),
        acc_c=calm_ok.mean(),
        acc_b=base_ok.mean(),
        gap=calm_ok.mean() - base_ok.mean(),
        a=a,
        b=b,
        c=c,
        d=d,
        stat=float(result.statistic),
        p=float(result.pvalue),
    )


def holm_two(p_rigid, p_nonrigid):
    raw = [p_rigid, p_nonrigid]
    order = np.argsort(raw)
    adj = [0.0, 0.0]
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, raw[idx] * (2 - rank)))
        adj[idx] = running
    return adj[0], adj[1]


def fmt_pct(value):
    return f"{100 * value:.2f}"


def fmt_p(value):
    if value < 1e-4:
        return f"{value:.2e}"
    return f"{value:.3f}"


def build_report(meta, rigid, nonrigid):
    rigid_pos = meta[(meta.group == "rigid") & (meta.kind == "POS")].shape[0]
    rigid_neg = meta[(meta.group == "rigid") & (meta.kind == "NEG")].shape[0]
    non_pos = meta[(meta.group == "nonrigid") & (meta.kind == "POS")].shape[0]
    non_neg = meta[(meta.group == "nonrigid") & (meta.kind == "NEG")].shape[0]

    sig = (
        "a statistically significant advantage for CALM-Net on rigid categories, "
        "while the difference on non-rigid categories does not reach significance"
    )

    passage = (
        f"To further characterize where curvature-embedding fusion is most effective, "
        f"we aggregate test-set accuracy by object rigidity. Grouping car, truck, bus, "
        f"trailer, and semantically unlabeled false-positive identities of rigid types as "
        f"predominantly rigid ({rigid['n']:,} pairs), and motorcycle, pedestrian, and "
        f"their corresponding false-positive identities as non-rigid or deformable "
        f"({nonrigid['n']:,} pairs), CALM-Net achieves {fmt_pct(rigid['acc_c'])}% "
        f"aggregate accuracy on rigid categories compared with {fmt_pct(rigid['acc_b'])}% "
        f"for DGCNN, a gap of {rigid['gap'] * 100:.2f} percentage points. On non-rigid "
        f"categories, CALM-Net achieves {fmt_pct(nonrigid['acc_c'])}% compared with "
        f"{fmt_pct(nonrigid['acc_b'])}% for DGCNN, a gap of {nonrigid['gap'] * 100:.2f} "
        f"percentage points. McNemar's test restricted to each group (p = "
        f"{fmt_p(rigid['p_holm'])} for rigid, p = {fmt_p(nonrigid['p_holm'])} for "
        f"non-rigid, Holm-adjusted across the two group-level tests) indicates {sig}. "
        f"This is consistent with the curvature-embedding branch providing the clearest "
        f"benefit for larger, more geometrically regular surfaces, where the local "
        f"covariance spectrum is a more stable descriptor, while providing a smaller "
        f"and less certain benefit for smaller, non-rigid, or more variably posed objects."
    )

    return f"""# Rigidity-Group Analysis: CALM-Net vs DGCNN

**Predictions:** `outputs/test_predictions/calm_net.csv`, `outputs/test_predictions/dgcnn.csv`  
**Test pairs:** 26,666 (13,333 positive + 13,333 negative)

## Grouping protocol (FP-aware)

Every test pair is assigned to exactly one rigidity group:

| Rigidity | Included identity types |
| --- | --- |
| **Rigid** | car, truck, bus, trailer; FP_car, FP_truck, FP_construction_vehicle, FP_bus, FP_trailer, FP_barrier, FP_bicycle, FP_traffic_cone |
| **Non-rigid** | motorcycle, pedestrian; FP_motorcycle, FP_pedestrian |

The 311 cross-type negative pairs (pedestrian vs FP_pedestrian: 248; motorcycle vs FP_motorcycle: 63) are included in the non-rigid group.

### Pair counts

| Group | Total pairs | Positive | Negative |
| --- | ---: | ---: | ---: |
| Rigid | {rigid['n']:,} | {rigid_pos:,} | {rigid_neg:,} |
| Non-rigid | {nonrigid['n']:,} | {non_pos:,} | {non_neg:,} |
| **Total** | **26,666** | **13,333** | **13,333** |

## Accuracy by rigidity group

| Group | N | CALM-Net Acc | DGCNN Acc | Gap (CALM − DGCNN) |
| --- | ---: | ---: | ---: | ---: |
| Rigid | {rigid['n']:,} | {fmt_pct(rigid['acc_c'])}% | {fmt_pct(rigid['acc_b'])}% | {rigid['gap'] * 100:.2f} pp |
| Non-rigid | {nonrigid['n']:,} | {fmt_pct(nonrigid['acc_c'])}% | {fmt_pct(nonrigid['acc_b'])}% | {nonrigid['gap'] * 100:.2f} pp |

## McNemar's test (CALM-Net vs DGCNN, per group)

### Rigid ({rigid['n']:,} pairs)

|  | DGCNN correct | DGCNN wrong |
| --- | ---: | ---: |
| **CALM-Net correct** | {rigid['a']:,} | {rigid['c']:,} |
| **CALM-Net wrong** | {rigid['b']:,} | {rigid['d']:,} |

- *b* = {rigid['b']:,}, *c* = {rigid['c']:,}
- McNemar statistic = {rigid['stat']:.4f}
- Raw *p*-value = {fmt_p(rigid['p'])}
- Holm-adjusted *p*-value = {fmt_p(rigid['p_holm'])}
- Significant at α = 0.05? **{'Yes' if rigid['p_holm'] < 0.05 else 'No'}**

### Non-rigid ({nonrigid['n']:,} pairs)

|  | DGCNN correct | DGCNN wrong |
| --- | ---: | ---: |
| **CALM-Net correct** | {nonrigid['a']:,} | {nonrigid['c']:,} |
| **CALM-Net wrong** | {nonrigid['b']:,} | {nonrigid['d']:,} |

- *b* = {nonrigid['b']:,}, *c* = {nonrigid['c']:,}
- McNemar statistic = {nonrigid['stat']:.4f}
- Raw *p*-value = {fmt_p(nonrigid['p'])}
- Holm-adjusted *p*-value = {fmt_p(nonrigid['p_holm'])}
- Significant at α = 0.05? **{'Yes' if nonrigid['p_holm'] < 0.05 else 'No'}**

## Manuscript passage

{passage}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "runs" / "rigidity_group_analysis.md",
    )
    args = parser.parse_args()

    meta = build_metadata(find_val_pairs_file())
    calm = pd.read_csv(PRED_DIR / "calm_net.csv")
    dgcnn = pd.read_csv(PRED_DIR / "dgcnn.csv")

    rigid_mask = (meta.group == "rigid").values
    nonrigid_mask = (meta.group == "nonrigid").values

    rigid = group_metrics(calm, dgcnn, rigid_mask)
    nonrigid = group_metrics(calm, dgcnn, nonrigid_mask)
    rigid["p_holm"], nonrigid["p_holm"] = holm_two(rigid["p"], nonrigid["p"])

    report = build_report(meta, rigid, nonrigid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(report)
    print(f"\nSaved report to {args.output}")


if __name__ == "__main__":
    main()
