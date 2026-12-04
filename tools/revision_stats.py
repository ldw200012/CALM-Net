#!/usr/bin/env python3
"""All statistics/tables for the revision from the deterministic prediction CSVs.

  python tools/revision_stats.py          (inside docker; needs pandas/scipy)
Writes revision/results/v3/tables/{summary.md, *.tex, numbers.json}.
Every section is optional: a missing prediction file is reported and skipped.
"""
import json, re, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
PRED = REPO / "revision/results/v3/predictions"
RANGE_CSV = REPO / "revision/results/v3/range/observation_metadata_truerange.csv"
OUT = REPO / "revision/results/v3/tables"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [11, 22, 33, 42, 66]
IDX = {0: "car", 1: "truck", 3: "bus", 4: "trailer", 6: "motorcycle", 8: "pedestrian"}
RIGID, NONRIGID = {0, 1, 3, 4}, {6, 8}
MAIN = [("CALM-Net", "calm_net"), ("DGCNN", "dgcnn"), ("Point Transformer", "pt"),
        ("PointNet", "pointnet"), ("PointNeXt", "pointnext"), ("DeepGCN", "deepgcn")]
MD, NUM = [], {}


def say(s=""):
    MD.append(s)


def load(tag):
    p = PRED / f"{tag}.csv"
    return pd.read_csv(p) if p.exists() else None


def f1s(pred, gt):
    pred = pred.astype(float); gt = gt.astype(float); pos, neg = gt == 1, gt == 0
    rp = pred[pos].sum() / (gt[pos].sum() + 1e-6); pp = pred[pos].sum() / (pred.sum() + 1e-6)
    rn = (1 - pred[neg]).sum() / ((1 - gt[neg]).sum() + 1e-6); pn = (1 - pred[neg]).sum() / ((1 - pred).sum() + 1e-6)
    return 2 * pp * rp / (pp + rp + 1e-6), 2 * pn * rn / (pn + rn + 1e-6)


def metrics(df):
    gt, pr = df["gt"].values, df["pred"].values; ok = gt == pr
    m = dict(acc=ok.mean()); m["f1_pos"], m["f1_neg"] = f1s(pr, gt)
    for i, n in IDX.items():
        s = df["cls1"].values == i; m[f"acc_{n}"] = ok[s].mean()
    m["acc_unl"] = ok[np.maximum(df["cls1"].values, df["cls2"].values) >= 10].mean()
    m["macro"] = np.mean([m[f"acc_{n}"] for n in IDX.values()])
    m["acc_rigid"] = ok[df["cls1"].isin(RIGID).values].mean(); m["acc_nonrigid"] = ok[df["cls1"].isin(NONRIGID).values].mean()
    m["prob_pos"] = df.loc[gt == 1, "prob"].mean(); m["prob_neg"] = df.loc[gt == 0, "prob"].mean(); m["margin"] = m["prob_pos"] - m["prob_neg"]
    m["fp_rate"] = (pr[gt == 0] == 1).mean(); m["fn_rate"] = (pr[gt == 1] == 0).mean()
    return m


def mcnemar(a_ok, b_ok):
    b = int((~a_ok & b_ok).sum()); c = int((a_ok & ~b_ok).sum())
    if b + c == 0: return b, c, 0.0, 1.0
    if b + c < 25:
        p = min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5)); return b, c, float(min(b, c)), float(p)
    s = (abs(b - c) - 1) ** 2 / (b + c); return b, c, float(s), float(stats.chi2.sf(s, 1))


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); adj = np.empty_like(ps); m = len(ps); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def fmt(x, d=2): return f"{100*x:.{d}f}"


# ------------------------------------------------------------------ 1. main table
say("# Revision statistics (deterministic FPS evaluation)\n")
per_seed = {}
for name, slug in MAIN:
    rows = {}
    for s in SEEDS:
        df = load(f"{slug}_s{s}")
        if df is not None: rows[s] = metrics(df)
    if rows: per_seed[name] = rows
cols = ["acc", "f1_pos", "f1_neg", "acc_car", "acc_truck", "acc_bus", "acc_trailer", "acc_motorcycle", "acc_pedestrian", "acc_unl", "macro"]
say("## 1. Main table (mean ± sample std over seeds; single-seed models show one value)\n")
say("| Model | seeds | " + " | ".join(cols) + " |"); say("|---|---|" + "---|" * len(cols))
summary = {}
for name, rows in per_seed.items():
    arr = pd.DataFrame(rows).T; mean, std = arr.mean(), arr.std(ddof=1) if len(arr) > 1 else arr.iloc[0] * 0
    summary[name] = dict(n=len(arr), mean=mean.to_dict(), std=std.to_dict(), seeds=sorted(rows))
    say(f"| {name} | {sorted(rows)} | " + " | ".join(f"{fmt(mean[c])}±{fmt(std[c])}" if len(arr) > 1 else fmt(mean[c]) for c in cols) + " |")
NUM["main"] = summary
# LaTeX rows
tex = []
means = {n: summary[n]["mean"] for n in summary}
for c in cols:
    pass
def rank_marks(c):
    v = sorted(((means[n][c], n) for n in means), reverse=True); return {v[0][1]: "\\textbf{%s}", v[1][1]: "\\underline{%s}"} if len(v) > 1 else {}
marks = {c: rank_marks(c) for c in cols[:-1]}
for name, _ in MAIN:
    if name not in summary: continue
    S = summary[name]; cells, cells2 = [], []
    for c in cols[:-1]:
        v = fmt(S["mean"][c]); v = marks[c].get(name, "%s") % v; cells.append(v)
        cells2.append(f"$\\pm${fmt(S['std'][c])}" if S["n"] > 1 else "")
    tex.append(f"% {name} ({S['n']} seeds {S['seeds']})\n& " + " & ".join(cells) + " \\\\\n& " + " & ".join(cells2) + " \\\\ \\hline")
open(OUT / "table_main_rows.tex", "w").write("\n".join(tex) + "\n")

# ------------------------------------------------------------------ 2. seed-paired tests
say("\n## 2. Seed-paired comparisons (CALM-Net minus baseline, percentage points)\n")
tests = {}
if "CALM-Net" in per_seed:
    calm = per_seed["CALM-Net"]
    for key in ["acc", "acc_rigid", "acc_nonrigid", "macro", "f1_pos", "f1_neg"]:
        ps, rows_ = [], []
        for base in ["DGCNN", "Point Transformer", "PointNet", "PointNeXt", "DeepGCN"]:
            if base not in per_seed: continue
            common = sorted(set(calm) & set(per_seed[base]))
            if len(common) < 2: continue
            d = np.array([calm[s][key] - per_seed[base][s][key] for s in common]) * 100
            t, p = stats.ttest_rel([calm[s][key] for s in common], [per_seed[base][s][key] for s in common])
            try: w = stats.wilcoxon(d).pvalue
            except Exception: w = np.nan
            rows_.append(dict(base=base, key=key, seeds=common, diffs=d.round(3).tolist(), mean=d.mean(), std=d.std(ddof=1), t=float(t), df=len(common) - 1, p=float(p), wilcoxon_p=float(w), all_positive=bool((d > 0).all())))
            ps.append(p)
        adj = holm(ps) if ps else []
        for r, a in zip(rows_, adj): r["p_holm"] = float(a)
        tests[key] = rows_
        for r in rows_:
            say(f"- {key} vs {r['base']}: diffs {r['diffs']} mean {r['mean']:.2f}±{r['std']:.2f}, t({r['df']})={r['t']:.2f}, p={r['p']:.2e}, Holm p={r['p_holm']:.2e}, Wilcoxon p={r['wilcoxon_p']:.3f}, all positive={r['all_positive']}")
    NUM["paired_tests"] = tests
    if "DGCNN" in per_seed:
        e_c = 1 - np.mean([calm[s]["acc"] for s in SEEDS if s in calm]); e_d = 1 - np.mean([per_seed["DGCNN"][s]["acc"] for s in SEEDS if s in per_seed["DGCNN"]])
        NUM["error_reduction_vs_dgcnn"] = dict(err_calm=e_c, err_dgcnn=e_d, relative=(e_d - e_c) / e_d)
        say(f"- error rate: DGCNN {100*e_d:.2f}% -> CALM-Net {100*e_c:.2f}% (relative reduction {100*(e_d-e_c)/e_d:.1f}%)")
        fp_c = np.mean([calm[s]["fp_rate"] for s in calm]); fp_d = np.mean([per_seed['DGCNN'][s]['fp_rate'] for s in per_seed['DGCNN']])
        fn_c = np.mean([calm[s]["fn_rate"] for s in calm]); fn_d = np.mean([per_seed['DGCNN'][s]['fn_rate'] for s in per_seed['DGCNN']])
        NUM["fp_fn"] = dict(fp_calm=fp_c, fp_dgcnn=fp_d, fn_calm=fn_c, fn_dgcnn=fn_d)
        say(f"- false-match rate (neg pairs predicted same): DGCNN {100*fp_d:.2f}% -> CALM {100*fp_c:.2f}%; missed-match rate: DGCNN {100*fn_d:.2f}% -> CALM {100*fn_c:.2f}%")

# ------------------------------------------------------------------ 3. McNemar
say("\n## 3. McNemar tests (seed 66), CALM-Net vs baselines\n")
calm66 = load("calm_net_s66"); mc = []
if calm66 is not None:
    ok_c = (calm66["gt"] == calm66["pred"]).values
    for name, slug in MAIN[1:]:
        df = load(f"{slug}_s66")
        if df is None: continue
        assert (df["pair_id"].values == calm66["pair_id"].values).all()
        b, c, s, p = mcnemar(ok_c, (df["gt"] == df["pred"]).values)
        mc.append(dict(baseline=name, b=b, c=c, stat=s, p=p, acc_base=float((df["gt"] == df["pred"]).mean())))
    for r, a in zip(mc, holm([r["p"] for r in mc])): r["p_holm"] = float(a)
    say("| Baseline | b (CALM wrong only) | c (baseline wrong only) | stat | p raw | p Holm |"); say("|---|---|---|---|---|---|")
    for r in mc: say(f"| {r['baseline']} | {r['b']} | {r['c']} | {r['stat']:.2f} | {r['p']:.2e} | {r['p_holm']:.2e} |")
    NUM["mcnemar_s66"] = mc; NUM["acc_calm_s66"] = float(ok_c.mean())
    # per-seed CALM vs DGCNN
    ps = []
    for s in SEEDS:
        a, b_ = load(f"calm_net_s{s}"), load(f"dgcnn_s{s}")
        if a is None or b_ is None: continue
        bb, cc, st, p = mcnemar((a["gt"] == a["pred"]).values, (b_["gt"] == b_["pred"]).values); ps.append(dict(seed=s, b=bb, c=cc, stat=st, p=p))
    for r, a in zip(ps, holm([r["p"] for r in ps])): r["p_holm"] = float(a)
    NUM["mcnemar_calm_vs_dgcnn_per_seed"] = ps
    say("\nPer-seed McNemar CALM-Net vs DGCNN: " + "; ".join(f"seed {r['seed']}: b={r['b']}, c={r['c']}, p={r['p']:.1e} (Holm {r['p_holm']:.1e})" for r in ps))
    # rigid / non-rigid McNemar seed 66
    dg66 = load("dgcnn_s66")
    if dg66 is not None:
        ok_d = (dg66["gt"] == dg66["pred"]).values; grp = {}
        for gname, cls in [("rigid", RIGID), ("nonrigid", NONRIGID)]:
            m = calm66["cls1"].isin(cls).values; b, c, s, p = mcnemar(ok_c[m], ok_d[m])
            grp[gname] = dict(n=int(m.sum()), acc_calm=float(ok_c[m].mean()), acc_dgcnn=float(ok_d[m].mean()), b=b, c=c, stat=s, p=p)
        for (g, r), a in zip(grp.items(), holm([r["p"] for r in grp.values()])): r["p_holm"] = float(a)
        NUM["rigidity_mcnemar_s66"] = grp
        say("\nRigidity groups (seed 66): " + json.dumps(grp))

# ------------------------------------------------------------------ 4. class counts
say("\n## 4. Test-pair counts by anchor class\n")
if calm66 is not None:
    cnt = {n: int((calm66["cls1"] == i).sum()) for i, n in IDX.items()}
    cnt_pos = {n: int(((calm66["cls1"] == i) & (calm66["gt"] == 1)).sum()) for i, n in IDX.items()}
    unl = int((np.maximum(calm66["cls1"], calm66["cls2"]) >= 10).sum())
    unl_neg = int(((np.maximum(calm66["cls1"], calm66["cls2"]) >= 10)).sum())
    other = int((~calm66["cls1"].isin(list(IDX))).sum())
    n_obj = {n: int(calm66.loc[calm66["cls1"] == i, "tok1"].nunique()) for i, n in IDX.items()}
    NUM["test_counts"] = dict(pairs=cnt, positive_pairs=cnt_pos, unlabeled_pairs=unl, other=other, identities=n_obj, total=int(len(calm66)))
    say(json.dumps(NUM["test_counts"]))
    NUM["train_objects"] = dict(car=4097, truck=910, bus=199, trailer=285, motorcycle=63, bicycle=15, pedestrian=229)  # from training log

# ------------------------------------------------------------------ 5. knockouts
say("\n## 5. CurvEmbed knockouts (CALM-Net)\n")
ko = {}
for mode in ["zero", "mean", "shuffle"]:
    rows = {s: metrics(load(f"calm_net_s{s}_ko_{mode}")) for s in SEEDS if load(f"calm_net_s{s}_ko_{mode}") is not None}
    if rows:
        arr = pd.DataFrame(rows).T; ko[mode] = dict(seeds=sorted(rows), acc_mean=arr["acc"].mean(), acc_std=arr["acc"].std(ddof=1) if len(arr) > 1 else 0,
                                                 margin_mean=arr["margin"].mean(), prob_pos=arr["prob_pos"].mean(), prob_neg=arr["prob_neg"].mean(),
                                                 per_seed={int(s): float(rows[s]["acc"]) for s in rows})
        say(f"- {mode}: acc {fmt(ko[mode]['acc_mean'])}±{fmt(ko[mode]['acc_std'])} (seeds {sorted(rows)}), margin {ko[mode]['margin_mean']:.4f}")
if "CALM-Net" in summary:
    say(f"- full: acc {fmt(summary['CALM-Net']['mean']['acc'])}±{fmt(summary['CALM-Net']['std']['acc'])}, margin {summary['CALM-Net']['mean']['margin']:.4f} (p_pos {summary['CALM-Net']['mean']['prob_pos']:.4f}, p_neg {summary['CALM-Net']['mean']['prob_neg']:.4f})")
if "DGCNN" in summary:
    say(f"- DGCNN: margin {summary['DGCNN']['mean']['margin']:.4f} (p_pos {summary['DGCNN']['mean']['prob_pos']:.4f}, p_neg {summary['DGCNN']['mean']['prob_neg']:.4f})")
NUM["knockout"] = ko

# ------------------------------------------------------------------ 6. density
say("\n## 6. Input-density sweep\n")
dens = {}
for n in [48, 64, 96, 128, 192, 256]:
    row = {}
    for key, tag in [("calm_re", f"calm_net_s66_n{n}_re"), ("calm_pre", f"calm_net_s66_n{n}_pre"), ("calm_re_ko", f"calm_net_s66_n{n}_re_ko_zero"),
                     ("dgcnn", f"dgcnn_s66_n{n}"), ("pt", f"pt_s66_n{n}")]:
        df = load(tag) if n != 128 or key not in ("calm_pre",) else load("calm_net_s66")
        if df is not None: row[key] = metrics(df)["acc"]
    if n == 128:
        if "calm_re" not in row and load("calm_net_s66_n128_re") is not None: row["calm_re"] = metrics(load("calm_net_s66_n128_re"))["acc"]
        row.setdefault("calm_pre", metrics(load("calm_net_s66"))["acc"] if load("calm_net_s66") is not None else np.nan)
        if load("dgcnn_s66") is not None: row.setdefault("dgcnn", metrics(load("dgcnn_s66"))["acc"])
        if load("pt_s66") is not None: row.setdefault("pt", metrics(load("pt_s66"))["acc"])
        if load("calm_net_s66_ko_zero") is not None: row.setdefault("calm_re_ko", metrics(load("calm_net_s66_ko_zero"))["acc"])
    # multi-seed
    def seed_accs(fmt):
        out = {}
        for s in SEEDS:
            df = load(fmt.format(s=s, n=n))
            if df is not None: out[s] = metrics(df)["acc"]
        return out
    cs_re, cs_pre, ds = seed_accs("calm_net_s{s}_n{n}_re"), seed_accs("calm_net_s{s}_n{n}_pre"), seed_accs("dgcnn_s{s}_n{n}")
    if n == 128 and "CALM-Net" in per_seed:
        cs_pre = {s: per_seed["CALM-Net"][s]["acc"] for s in per_seed["CALM-Net"]}; ds = {s: per_seed["DGCNN"][s]["acc"] for s in per_seed.get("DGCNN", {})}
    for key, cs in [("calm_re", cs_re), ("calm_pre", cs_pre)]:
        if cs:
            v = list(cs.values()); row[f"{key}_seeds_mean"], row[f"{key}_seeds_std"], row[f"{key}_nseeds"] = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0, len(v)
        common = sorted(set(cs) & set(ds))
        if len(common) > 1:
            d = np.array([cs[s] - ds[s] for s in common]); row[f"gap_{key}_seeds_mean"], row[f"gap_{key}_seeds_std"], row[f"gap_{key}_p"] = float(d.mean()), float(d.std(ddof=1)), float(stats.ttest_rel([cs[s] for s in common], [ds[s] for s in common]).pvalue)
            row[f"gap_{key}_all_pos"] = bool((d > 0).all())
    if ds:
        v = list(ds.values()); row["dgcnn_seeds_mean"], row["dgcnn_seeds_std"] = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0
    if row: dens[n] = row
for n, r in dens.items(): say(f"- N={n}: " + ", ".join(f"{k}={fmt(v) if isinstance(v, float) and v < 1.5 else v}" for k, v in r.items()))
NUM["density"] = dens

# ------------------------------------------------------------------ 7. range strata (true range)
say("\n## 7. Stratification by true sensor range and point count\n")
if RANGE_CSV.exists() and calm66 is not None and load("dgcnn_s66") is not None:
    obs = pd.read_csv(RANGE_CSV); lut = obs.set_index(["object_token", "frame"])
    def attach(df):
        r1 = lut.reindex(list(zip(df["tok1"], df["frame1"])))["true_range_m"].values; r2 = lut.reindex(list(zip(df["tok2"], df["frame2"])))["true_range_m"].values
        df = df.copy(); df["range_max"] = np.maximum(r1, r2); df["range_mean"] = (r1 + r2) / 2; df["range_min"] = np.minimum(r1, r2)
        df["npts_mean"] = (df["npts1"] + df["npts2"]) / 2; df["npts_min"] = np.minimum(df["npts1"], df["npts2"]); return df
    c = attach(calm66); d = load("dgcnn_s66"); ok_c = (c["gt"] == c["pred"]).values; ok_d = (d["gt"] == d["pred"]).values
    strata = {}
    for var in ["range_max", "range_mean", "npts_mean", "npts_min"]:
        v = c[var].values; qs = np.nanquantile(v, [0, .2, .4, .6, .8, 1.0]); bins = np.clip(np.searchsorted(qs[1:-1], v, side="right"), 0, 4)
        rows = []
        for b in range(5):
            m = bins == b; bb, cc, st, p = mcnemar(ok_c[m], ok_d[m])
            # seed-averaged gap
            gaps = []
            for s in SEEDS:
                a_, b_ = load(f"calm_net_s{s}"), load(f"dgcnn_s{s}")
                if a_ is None or b_ is None: continue
                gaps.append(((a_["gt"] == a_["pred"]).values[m].mean() - (b_["gt"] == b_["pred"]).values[m].mean()) * 100)
            rows.append(dict(bin=b + 1, lo=float(qs[b]), hi=float(qs[b + 1]), n=int(m.sum()), pos_frac=float(c["gt"].values[m].mean()), acc_calm=float(ok_c[m].mean()), acc_dgcnn=float(ok_d[m].mean()),
                             gap_pp=float((ok_c[m].mean() - ok_d[m].mean()) * 100), b=bb, c=cc, stat=st, p=p, gap_seeds_mean=float(np.mean(gaps)) if gaps else np.nan, gap_seeds_std=float(np.std(gaps, ddof=1)) if len(gaps) > 1 else np.nan, gap_seeds_all_pos=bool(np.all(np.array(gaps) > 0)) if gaps else None))
        for r, a in zip(rows, holm([r["p"] for r in rows])): r["p_holm"] = float(a)
        # trend test: Cochran-Armitage-like via logistic? use Spearman of per-pair (calm-dgcnn correctness diff) vs variable
        diff = ok_c.astype(int) - ok_d.astype(int); rho, prho = stats.spearmanr(v, diff, nan_policy="omit")
        strata[var] = dict(bins=rows, spearman_rho=float(rho), spearman_p=float(prho))
        say(f"### {var}\n| bin | interval | n | pos frac | acc CALM | acc DGCNN | gap pp (s66) | gap pp seeds mean±std | b | c | p raw | p Holm |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows: say(f"| Q{r['bin']} | [{r['lo']:.2f}, {r['hi']:.2f}] | {r['n']} | {r['pos_frac']:.3f} | {fmt(r['acc_calm'])} | {fmt(r['acc_dgcnn'])} | {r['gap_pp']:.2f} | {r['gap_seeds_mean']:.2f}±{r['gap_seeds_std']:.2f} | {r['b']} | {r['c']} | {r['p']:.2e} | {r['p_holm']:.2e} |")
        say(f"Spearman(variable, per-pair correctness difference) rho={rho:.4f}, p={prho:.2e}\n")
    NUM["strata"] = strata
    # descriptor drift vs true range (corner planarity relative to densest observation of the same instance)
    o = obs[obs.instance_id.notna()].copy(); o = o[~o.is_fp.astype(bool)]
    ref = o.loc[o.groupby("instance_id")["num_points"].idxmax()].set_index("instance_id")
    o["dP"] = o["planarity"].values - ref.loc[o.instance_id, "planarity"].values; o["dR"] = o["true_range_m"].values - ref.loc[o.instance_id, "true_range_m"].values
    o["dS"] = o["surface_variation"].values - ref.loc[o.instance_id, "surface_variation"].values
    nonref = o[o.index.isin(set(o.index) - set(ref.index.map(lambda i: o.index[o.instance_id == i][0]))) & (o["dR"] != 0)]
    nonref = o[o["num_points"].values != ref.loc[o.instance_id, "num_points"].values]
    qs = np.quantile(nonref["true_range_m"], [0, .2, .4, .6, .8, 1]); bins = np.clip(np.searchsorted(qs[1:-1], nonref["true_range_m"].values, side="right"), 0, 4)
    drift = []
    for b in range(5):
        m = bins == b; drift.append(dict(bin=b + 1, lo=float(qs[b]), hi=float(qs[b + 1]), n=int(m.sum()), dP_mean=float(nonref["dP"].values[m].mean()), dP_se=float(nonref["dP"].values[m].std(ddof=1) / np.sqrt(m.sum())),
                                      dS_mean=float(nonref["dS"].values[m].mean()), dS_se=float(nonref["dS"].values[m].std(ddof=1) / np.sqrt(m.sum())), median_pts=float(np.median(nonref["num_points"].values[m]))))
    rho1, p1 = stats.spearmanr(nonref["dR"], nonref["dP"]); rho2, p2 = stats.spearmanr(obs["true_range_m"], obs["planarity"]); rho3, p3 = stats.spearmanr(obs["true_range_m"], obs["num_points"])
    rho4, p4 = stats.spearmanr(nonref["dR"], nonref["dS"])
    NUM["descriptor_drift"] = dict(bins=drift, n_nonref=int(len(nonref)), n_instances=int(o.instance_id.nunique()), spearman_dR_dP=(float(rho1), float(p1)), spearman_dR_dS=(float(rho4), float(p4)),
                                   spearman_range_planarity=(float(rho2), float(p2)), spearman_range_npts=(float(rho3), float(p3)),
                                   spearman_true_vs_proxy=float(stats.spearmanr(obs["true_range_m"], obs["est_range_m"])[0]), range_desc=obs["true_range_m"].describe().to_dict())
    say("### Corner planarity drift vs true range (non-reference observations)\n" + json.dumps(NUM["descriptor_drift"], indent=1))
    pd.DataFrame(drift).to_csv(OUT / "descriptor_drift_true_range.csv", index=False)
    # save per-pair table with ranges for figures
    c[["pair_id", "gt", "range_max", "range_mean", "npts_mean", "npts_min"]].assign(ok_calm=ok_c, ok_dgcnn=ok_d).to_csv(OUT / "pairs_with_range.csv", index=False)

# ------------------------------------------------------------------ 8. ablation / variant rows
say("\n## 8. Ablation and geometric-input rows (Strong fusion head, seed 66)\n")
abl = {}
for tag in sorted(glob.glob(str(PRED / "abl_*_s66.csv")) + glob.glob(str(PRED / "curv_*_s66.csv")) + glob.glob(str(PRED / "legacy_*.csv"))):
    t = Path(tag).stem; m = metrics(load(t)); abl[t] = {k: float(m[k]) for k in ["acc", "f1_pos", "f1_neg", "macro", "margin"]}
    say(f"- {t}: acc {fmt(m['acc'])}, F1+ {fmt(m['f1_pos'])}, F1- {fmt(m['f1_neg'])}, macro {fmt(m['macro'])}")
NUM["ablation"] = abl

open(OUT / "summary.md", "w").write("\n".join(MD) + "\n")
json.dump(NUM, open(OUT / "numbers.json", "w"), indent=1, default=float)
print("\n".join(MD))
