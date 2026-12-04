#!/usr/bin/env python3
"""Pair-embedding separability (quantitative) + t-SNE figure (R2.1).

Uses the pooled observation embeddings saved by tools/eval_reid_predictions.py
(--save-embed). Pair embedding = |e1 - e2| as in the manuscript.
  python tools/revision_embedding_analysis.py --tags dgcnn_s66 calm_net_s66 calm_net_s66_ko_zero
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

REPO = Path(__file__).resolve().parents[1]; PRED = REPO / "revision/results/v3/predictions"; OUT = REPO / "revision/results/v3/mechanism"
LABEL = {"dgcnn_s66": "DGCNN", "calm_net_s66": "CALM-Net", "calm_net_s66_ko_zero": "CALM-Net, CurvEmbed zeroed",
         "pt_s66": "Point Transformer", "abl_ptdg_s66": "PT+DGCNN (no CurvEmbed)"}


MECH = REPO / "revision/results/v3/mechanism"


def pair_embeddings(tag, batch_size=128, source="z"):
    if source == "z":  # RTMM pair representation (max+avg pooled after symmetric cross-attention), from the mechanism pass
        f = np.load(MECH / f"{tag}_features.npz"); return f["z_pair"], f["gt"].astype(int)
    e = np.load(PRED / f"{tag}_embed.npz")["embed"]; df = pd.read_csv(PRED / f"{tag}.csv")
    n = len(df); e1, e2 = [], []; pos = 0
    for start in range(0, n, batch_size):
        nb = min(batch_size, n - start); blk = e[pos:pos + 2 * nb]; e1.append(blk[:nb]); e2.append(blk[nb:]); pos += 2 * nb
    assert pos == len(e)
    return np.abs(np.concatenate(e1) - np.concatenate(e2)), df["gt"].values.astype(int)


def subset(y, n_each, seed):
    r = np.random.RandomState(seed); p = r.choice(np.where(y == 1)[0], n_each, False); q = r.choice(np.where(y == 0)[0], n_each, False)
    return np.concatenate([p, q])


def knn_purity(X, y, k=10):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X); idx = nn.kneighbors(X, return_distance=False)[:, 1:]
    return float((y[idx] == y[:, None]).mean())


def fisher_ratio(X, y):
    m1, m0 = X[y == 1].mean(0), X[y == 0].mean(0)
    sw = X[y == 1].var(0).sum() + X[y == 0].var(0).sum()
    return float(((m1 - m0) ** 2).sum() / (sw + 1e-12))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--n-pairs", type=int, default=3000)
    ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--source", default="z", choices=["z", "embed"]); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); res = {}; panels = []
    for tag in a.tags:
        X, y = pair_embeddings(tag, source=a.source); Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        sil, pur = [], []
        for r in range(a.repeats):
            s = subset(y, a.n_pairs // 2, r); sil.append(silhouette_score(Xn[s], y[s])); pur.append(knn_purity(Xn[s], y[s]))
        res[tag] = dict(silhouette_mean=float(np.mean(sil)), silhouette_std=float(np.std(sil, ddof=1)),
                        knn10_purity_mean=float(np.mean(pur)), knn10_purity_std=float(np.std(pur, ddof=1)),
                        fisher_ratio_full=fisher_ratio(Xn, y), n_pairs=int(len(y)))
        s = subset(y, a.n_pairs // 2, 0); Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(Xn[s])
        panels.append((tag, Z, y[s])); print(tag, json.dumps(res[tag]))
    json.dump(res, open(OUT / f"embedding_separability_{a.source}.json", "w"), indent=1)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), squeeze=False)
    for ax, (tag, Z, ys) in zip(axes[0], panels):
        ax.scatter(Z[ys == 0, 0], Z[ys == 0, 1], s=4, c="#d62728", alpha=.45, label="different identity", rasterized=True)
        ax.scatter(Z[ys == 1, 0], Z[ys == 1, 1], s=4, c="#1f77b4", alpha=.45, label="same identity", rasterized=True)
        m = res[tag]; ax.set_title(f"{LABEL.get(tag, tag)}\nsilhouette {m['silhouette_mean']:.3f}, kNN purity {m['knn10_purity_mean']:.3f}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0][0].legend(loc="lower left", fontsize=8, markerscale=3)
    fig.tight_layout(); fig.savefig(OUT / f"tsne_pair_{a.source}.png", dpi=200); fig.savefig(OUT / f"tsne_pair_{a.source}.pdf")
    print("wrote", OUT / f"tsne_pair_{a.source}.png")


if __name__ == "__main__":
    main()
