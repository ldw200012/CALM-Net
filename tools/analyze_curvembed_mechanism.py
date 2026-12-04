#!/usr/bin/env python3
"""Mechanistic analyses for CurvEmbed (Reviewer 2, Comment #1).

Compares the plain **DGCNN** baseline against **CALM-Net** (the strengthened
``ED_DualReID_Strong`` backbone: PT + DGCNN + CurvEmbed with 128+128 fusion,
``ED_conv_out=32``, SE-gate + residual).

Produces:
  1) Match-score margin / identity-separation stats from freshly regenerated
     full-set prediction CSVs (fps subsampling)
  2) Branch complementarity (cosine + linear CKA) + embedding separation
     (DGCNN is a single-branch baseline; PT-vs-DGCNN complementarity, CurvEmbed
     knockout, and the final-mixer weight split are computed for CALM-Net only)
  3) Inference-time CurvEmbed knockout accuracy on CALM-Net
  4) t-SNE of pair embeddings (DGCNN vs CALM-Net)

Input subsampling is forced to **fps**.  GPU selection is configurable via the
``ANALYSIS_GPU`` environment variable (default ``1``) so the run does not
interrupt jobs on other GPUs; this must be set before torch is imported, which
is why the pin happens at module import time below.

  ANALYSIS_GPU=1 python tools/analyze_curvembed_mechanism.py
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# --- GPU pin (MUST run before torch is imported) --------------------------------
# Project convention is GPU 3, but that is frequently occupied by other
# terminals' training jobs.  Allow an override via ANALYSIS_GPU (default 1).
TARGET_GPU = os.environ.get("ANALYSIS_GPU", "1")
_prev = os.environ.get("CUDA_VISIBLE_DEVICES")
if _prev not in (None, "", TARGET_GPU):
    raise RuntimeError(
        f"CUDA_VISIBLE_DEVICES is already set to {_prev!r}; this run targets "
        f"GPU {TARGET_GPU!r}. Unset it or set ANALYSIS_GPU to match."
    )
os.environ["CUDA_VISIBLE_DEVICES"] = TARGET_GPU

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from mmcv.runner import load_checkpoint
from mmengine.config import Config
from sklearn.manifold import TSNE
from torch.utils.data import Subset

from mmdet.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from tools.train import apply_dataset_overrides


OUT_DIR = REPO_ROOT / "results" / "curvembed_mechanism"
PRED_OUT = OUT_DIR / "predictions"
GPU_LOG = OUT_DIR / "gpu_log.txt"


MODELS = {
    "DGCNN": {
        "display": "DGCNN (baseline)",
        "slug": "dgcnn",
        "config": "testing_dgcnn",
        "checkpoint": "revision66_260629_115119_dgcnn/best_val_match_acc_epoch_1930",
        "load_dims": 3,          # plain DGCNN consumes xyz only
        "has_curv": False,
    },
    "CALM-Net": {
        "display": "CALM-Net (PT+DGCNN+CurvEmbed, ED_DualReID_Strong)",
        "slug": "calm_net",
        "config": "testing_mpfan_strong",
        "checkpoint": "revision66_261008_015120_mpfan/best_val_match_acc_epoch_1980",
        "load_dims": 6,          # xyz + 3 eigenvalues
        "has_curv": True,
    },
}


# --------------------------------------------------------------------------------
# GPU / seed utilities
# --------------------------------------------------------------------------------
def log_gpu_state(log_path: Path, tag: str) -> None:
    """Append a timestamped snapshot of the selected GPU to ``log_path``."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
    except Exception as exc:  # nvidia-smi absent / wedged
        smi = f"<nvidia-smi failed: {exc}>"
    torch_line = (
        f"torch {torch.__version__} available={torch.cuda.is_available()} "
        f"visible_count={torch.cuda.device_count()} "
        f"current_device={torch.cuda.current_device()} "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}"
    )
    lines = [
        f"=== {tag} @ {_dt.datetime.now().isoformat(timespec='seconds')} ===",
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} "
        f"(physical GPU {TARGET_GPU}, addressed in code as cuda:0)",
        "nvidia-smi (all GPUs):",
        smi,
        torch_line,
        "",
    ]
    with open(log_path, "a") as f:
        f.write("\n".join(lines) + "\n")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------
# Similarity metrics
# --------------------------------------------------------------------------------
def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_n = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_n = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return (a_n * b_n).sum(axis=1)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between dual feature matrices (n, d1) and (n, d2)."""
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xtx = x.T @ x
    yty = y.T @ y
    xty = x.T @ y
    hsic_xy = (xty ** 2).sum()
    hsic_xx = (xtx ** 2).sum()
    hsic_yy = (yty ** 2).sum()
    return float(hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-12))


def score_margin_table(pred_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in pred_frames.items():
        gt = df["ground_truth_label"].to_numpy().astype(int)
        prob = df["predicted_prob"].to_numpy().astype(float)
        pred = df["predicted_label"].to_numpy().astype(int)
        pos = gt == 1
        neg = gt == 0
        rows.append(
            {
                "model": name,
                "acc": float((pred == gt).mean()),
                "mean_prob_pos": float(prob[pos].mean()),
                "mean_prob_neg": float(prob[neg].mean()),
                "score_margin": float(prob[pos].mean() - prob[neg].mean()),
                "mean_logit_proxy": float(
                    np.log(prob[pos] + 1e-8).mean() - np.log(1.0 - prob[neg] + 1e-8).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------
# Data / model loading
# --------------------------------------------------------------------------------
def _balanced_subset_indices(dataset, max_pairs, seed: int):
    """Interleave positives/negatives (dataset stores all positives first)."""
    n_pos = len(dataset.val_positives)
    n_neg = len(dataset.val_negatives)
    total = n_pos + n_neg
    if max_pairs is None or max_pairs >= total:
        return list(range(total))
    rng = np.random.RandomState(seed)
    n_each = min(max_pairs // 2, n_pos, n_neg)
    pos_idx = rng.choice(np.arange(0, n_pos), size=n_each, replace=False)
    neg_idx = rng.choice(np.arange(n_pos, n_pos + n_neg), size=n_each, replace=False)
    return np.concatenate([pos_idx, neg_idx]).astype(int).tolist()


def build_test_loader(cfg_path: str, load_dims: int, seed: int, batch_size: int, max_pairs):
    cfg = Config.fromfile(cfg_path)
    apply_dataset_overrides(cfg, load_dims, "fps")  # input subsampling forced to fps
    cfg.seed = seed
    dataset = build_dataset(cfg.data.test, dict(test_mode=True))
    indices = _balanced_subset_indices(dataset, max_pairs, seed)
    subset = Subset(dataset, indices)
    loader = build_dataloader(
        subset,
        samples_per_gpu=batch_size,
        workers_per_gpu=min(4, cfg.data.workers_per_gpu),
        num_gpus=1,
        dist=False,
        shuffle=False,
        persistent_workers=False,
        prefetch_factor=2,
    )
    return cfg, dataset, loader


def load_reid_model(cfg, spec: dict, runs_root: str = "runs"):
    """Build the ReIDNet straight from the testing config and load weights.

    The testing configs already declare the correct backbone (``DGCNN`` with the
    downsample MLP, or ``ED_DualReID_Strong``), so no backbone surgery is needed.
    """
    model = build_model(cfg.model)
    model.init_weights()
    ckpt_path = REPO_ROOT / runs_root / f"{spec['checkpoint']}.pth"
    load_checkpoint(model, str(ckpt_path), map_location="cpu")
    return model.cuda().eval()


# --------------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------------
def _mean_pool(h: torch.Tensor) -> torch.Tensor:
    # h: (B, C, N) -> (B, C)
    return h.mean(dim=-1)


def _pool_cat(h: torch.Tensor) -> torch.Tensor:
    # max+avg pool used by the RTMM match-head inputs
    x1 = F.adaptive_max_pool1d(h, 1).view(h.size(0), -1)
    x2 = F.adaptive_avg_pool1d(h, 1).view(h.size(0), -1)
    return torch.cat((x1, x2), 1)


@torch.no_grad()
def calm_internals(backbone, pointcloud, numpoints, knockout: bool = False):
    """Replicate ``ED_DualReID_Strong.forward`` while exposing intermediates.

    Must stay byte-for-byte faithful to the backbone's forward so the extracted
    ``final`` features drive the match head exactly as in test.
    """
    xyz, eigenvalues = backbone._break_up_pc(pointcloud)
    _, h1 = backbone.sub1_SA(xyz, numpoints)                       # PT branch
    _, h2 = backbone.sub2_DG(xyz.permute(0, 2, 1), numpoints)      # DGCNN branch
    h2_ = F.relu(backbone.DG_bn1(backbone.DG_conv1(h2)))
    h2_ = F.relu(backbone.DG_bn2(backbone.DG_conv2(h2_)))
    h2_ = F.relu(backbone.DG_bn3(backbone.DG_conv3(h2_)))          # [B, SA_conv_out, N]

    f = torch.cat((h1, h2_), dim=1)
    f_ = F.relu(backbone.bn1(backbone.conv1(f)))
    f_ = F.relu(backbone.bn2(backbone.conv2(f_)))                  # [B, conv_out, N]

    curv = backbone.sub3_ED(xyz, eigenvalues).permute(0, 2, 1)     # [B, ED_conv_out, N]
    if knockout:
        curv = torch.zeros_like(curv)

    z = torch.cat((f_, curv), dim=1)
    w = backbone.gate(z.mean(dim=-1)).unsqueeze(-1)                # SE channel gate
    z = z * w
    z_ = F.relu(backbone.bn_final(backbone.conv_final(z))) + f_    # residual onto main branch
    return dict(xyz=xyz, h_pt=h1, h_dg=h2_, fused=f_, curv=curv, final=z_)


@torch.no_grad()
def match_logits(model, h1, h2, xyz1, xyz2):
    """Identical to ReIDNet.match_forward's prediction path (xcorr_eff + match head)."""
    match_in, _, _ = model.xcorr_eff(h1, xyz1, h2, xyz2)
    match_in = model.get_pooled_feats(match_in)
    return model.match_head(match_in).squeeze(1)


def _unwrap_dc(batch, key):
    """Unwrap mmcv DataContainer -> list[Tensor] for a single-GPU loader."""
    value = batch[key]
    if hasattr(value, "data"):
        value = value.data
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        value = value[0]
    return value


@torch.no_grad()
def collect_features(model, loader, spec: dict, knockout_curv: bool = False):
    has_curv = spec["has_curv"]
    numpoints = model.numpoints
    bags = {"embed": [], "logits": [], "gt": []}
    if has_curv:
        for k in ("h_pt", "h_dg", "fused", "curv"):
            bags[k] = []

    for batch in loader:
        sparse_1 = torch.stack(_unwrap_dc(batch, "sparse_1"), dim=0).cuda()
        sparse_2 = torch.stack(_unwrap_dc(batch, "sparse_2"), dim=0).cuda()
        id_1 = torch.cat(_unwrap_dc(batch, "id_1"), dim=0).cuda()
        id_2 = torch.cat(_unwrap_dc(batch, "id_2"), dim=0).cuda()
        b = sparse_1.size(0)

        if has_curv:
            pc = torch.cat([sparse_1, sparse_2], dim=0)
            feat = calm_internals(model.backbone, pc, numpoints, knockout=knockout_curv)
            xyz1, xyz2 = feat["xyz"][:b], feat["xyz"][b:]
            h1, h2 = feat["final"][:b], feat["final"][b:]
        else:
            # Plain DGCNN: use the model's real siamese path (includes downsample MLP)
            xyz1, xyz2, h1, h2 = model.siamese_forward(sparse_1, sparse_2)

        logits = match_logits(model, h1, h2, xyz1, xyz2)
        gt = (id_1 == id_2).float()

        bags["embed"].append(
            np.concatenate(
                [_pool_cat(h1).cpu().numpy(), _pool_cat(h2).cpu().numpy()], axis=1
            )
        )
        bags["logits"].append(logits.cpu().numpy())
        bags["gt"].append(gt.cpu().numpy())
        if has_curv:
            bags["h_pt"].append(_mean_pool(feat["h_pt"]).cpu().numpy())
            bags["h_dg"].append(_mean_pool(feat["h_dg"]).cpu().numpy())
            bags["fused"].append(_mean_pool(feat["fused"]).cpu().numpy())
            bags["curv"].append(_mean_pool(feat["curv"]).cpu().numpy())

    return {k: np.concatenate(v, axis=0) for k, v in bags.items() if v}


def predictions_to_df(feats: dict) -> pd.DataFrame:
    probs = 1.0 / (1.0 + np.exp(-feats["logits"]))
    gt = feats["gt"].astype(int)
    return pd.DataFrame(
        {
            "pair_index": np.arange(len(gt)),
            "ground_truth_label": gt,
            "predicted_prob": probs,
            "predicted_label": (probs >= 0.5).astype(int),
        }
    )


def _safe_mean(x: np.ndarray) -> float:
    return float(x.mean()) if x.size else float("nan")


def summarize_features(name: str, feats: dict) -> dict:
    gt = feats["gt"].astype(int)
    probs = 1.0 / (1.0 + np.exp(-feats["logits"]))
    pred = (probs >= 0.5).astype(int)
    pos, neg = gt == 1, gt == 0

    half = feats["embed"].shape[1] // 2
    emb_pos = cosine_rows(feats["embed"][pos, :half], feats["embed"][pos, half:])
    emb_neg = cosine_rows(feats["embed"][neg, :half], feats["embed"][neg, half:])

    summary = {
        "model": name,
        "n_pairs": int(len(gt)),
        "n_pos": int(pos.sum()),
        "n_neg": int(neg.sum()),
        "acc": float((pred == gt).mean()),
        "score_margin": float(_safe_mean(probs[pos]) - _safe_mean(probs[neg])),
        "embed_cos_pos": _safe_mean(emb_pos),
        "embed_cos_neg": _safe_mean(emb_neg),
    }
    summary["embed_cos_gap"] = summary["embed_cos_pos"] - summary["embed_cos_neg"]

    # Dual-branch complementarity only exists for CALM-Net.
    if "h_pt" in feats:
        h_pt, h_dg = feats["h_pt"], feats["h_dg"]
        d = min(h_pt.shape[1], h_dg.shape[1])
        summary["mean_cos_pt_dg"] = float(cosine_rows(h_pt[:, :d], h_dg[:, :d]).mean())
        summary["cka_pt_dg"] = float(linear_cka(h_pt, h_dg))
        fused, curv = feats["fused"], feats["curv"]
        d2 = min(fused.shape[1], curv.shape[1])
        summary["mean_cos_fused_curv"] = float(
            cosine_rows(fused[:, :d2], curv[:, :d2]).mean()
        )
        summary["curv_to_fused_l2_ratio"] = float(
            np.linalg.norm(curv, axis=1).mean()
            / (np.linalg.norm(fused, axis=1).mean() + 1e-8)
        )
    return summary


def curv_channel_weight_stats(model) -> dict:
    """Final-mixer (``conv_final``) weight mass on fused vs curvature channels.

    ED_DualReID_Strong: conv_final is Conv1d(conv_out + ED_conv_out -> conv_out),
    here (128, 160, 1): channels [:128] are the fused main branch, [128:] curvature.
    """
    w = model.backbone.conv_final.weight.detach().cpu().numpy().squeeze(-1)  # (128, 160)
    split = model.backbone.conv_final.weight.shape[1] - model.backbone.ED_conv_out
    fused_w = float(np.linalg.norm(w[:, :split]))
    curv_w = float(np.linalg.norm(w[:, split:]))
    return {
        "fused_channels": int(split),
        "curv_channels": int(model.backbone.ED_conv_out),
        "conv_final_fused_weight_l2": fused_w,
        "conv_final_curv_weight_l2": curv_w,
        "conv_final_curv_weight_fraction": float(curv_w / (fused_w + curv_w + 1e-8)),
    }


# --------------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------------
def make_tsne_figure(feats_a, name_a, feats_b, name_b, out_path: Path, seed: int, n_plot: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def sample_pair_feat(feats, n):
        emb = feats["embed"]
        gt = feats["gt"].astype(int)
        rng = np.random.RandomState(seed)
        pos_idx = np.where(gt == 1)[0]
        neg_idx = np.where(gt == 0)[0]
        n_each = min(n // 2, len(pos_idx), len(neg_idx))
        idx = np.concatenate(
            [rng.choice(pos_idx, n_each, replace=False), rng.choice(neg_idx, n_each, replace=False)]
        )
        d = emb.shape[1] // 2
        x = np.abs(emb[idx, :d] - emb[idx, d:])
        return x, gt[idx]

    xa, ga = sample_pair_feat(feats_a, n_plot)
    xb, gb = sample_pair_feat(feats_b, n_plot)
    # Per-model t-SNE (feature dims differ between DGCNN and CALM-Net).
    g = np.concatenate([ga, gb], axis=0)
    m = np.array([0] * len(ga) + [1] * len(gb))

    def embed_2d(x):
        perplexity = min(30, max(5, x.shape[0] // 4))
        return TSNE(
            n_components=2,
            perplexity=perplexity,
            learning_rate=200,
            n_iter=1000,
            random_state=seed,
            init="pca",
        ).fit_transform(x)

    za = embed_2d(xa)
    zb = embed_2d(xb)
    z = np.concatenate([za, zb], axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    for ax, model_id, title in zip(axes, [0, 1], [name_a, name_b]):
        mask = m == model_id
        ax.scatter(
            z[mask & (g == 1), 0], z[mask & (g == 1), 1],
            s=8, c="#1f77b4", alpha=0.55, label="same ID", linewidths=0,
        )
        ax.scatter(
            z[mask & (g == 0), 0], z[mask & (g == 0), 1],
            s=8, c="#d62728", alpha=0.55, label="diff ID", linewidths=0,
        )
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(frameon=False, markerscale=1.8, fontsize=8)
    fig.suptitle("t-SNE of |e1 - e2| pair embeddings", y=1.02, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------
def _df_to_md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    if df.empty:
        return "_empty_"
    cols = list(df.columns)

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return format(float(v), floatfmt)
        return str(v)

    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_markdown(out_dir: Path, csv_margins, feat_rows, knockout, weight_stats):
    feat_df = pd.DataFrame(feat_rows)
    lines = [
        "# CurvEmbed Mechanism Analysis (R2 Comment #1)",
        "",
        "Comparison: plain **DGCNN** baseline vs **CALM-Net** (`ED_DualReID_Strong`: "
        "PT + DGCNN + CurvEmbed, 128+128 fusion, `ED_conv_out=32`, SE-gate + residual).",
        "Input subsampling: **fps**. Full test set (balanced positives/negatives).",
        "",
        "## 1. Match-score margins from regenerated predictions (fps, new checkpoints)",
        "",
        "Higher score margin = clearer same-ID vs different-ID separation after RTMM. "
        "Prediction CSVs live under `predictions/`.",
        "",
        _df_to_md(csv_margins),
        "",
        "## 2. Branch complementarity and embedding separation",
        "",
        "- `mean_cos_pt_dg` / `cka_pt_dg`: similarity between mean-pooled PT and DGCNN "
        "branch outputs (CALM-Net only; undefined for the single-branch DGCNN baseline).",
        "- `mean_cos_fused_curv` / `curv_to_fused_l2_ratio`: curvature vs fused-branch "
        "alignment and relative magnitude (CALM-Net only).",
        "- `embed_cos_gap`: same-ID minus different-ID cosine of max+avg pooled "
        "observation embeddings.",
        "",
        _df_to_md(feat_df),
        "",
        "## 3. Inference-time CurvEmbed knockout (CALM-Net)",
        "",
        "Zero CurvEmbed channels before the SE-gate / final mixer; PT/DGCNN weights "
        "unchanged.",
        "",
        "```",
        json.dumps(knockout, indent=2),
        "```",
        "",
        "## 4. Final-mixer weight allocation (CALM-Net `conv_final`)",
        "",
        "```",
        json.dumps(weight_stats, indent=2),
        "```",
        "",
        "## 5. Visualization",
        "",
        "See `tsne_pair_embeddings.png` (DGCNN vs CALM-Net).",
        "",
        "## Interpretation notes for rebuttal",
        "",
        "- Knockout accuracy dropping relative to the intact CALM-Net shows CurvEmbed "
        "is actively used at fusion time.",
        "- A larger CALM-Net score margin vs the DGCNN baseline shows improved "
        "same-/different-ID separation of the fused representation.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines))
    csv_margins.to_csv(out_dir / "score_margins_from_csv.csv", index=False)
    feat_df.to_csv(out_dir / "feature_statistics.csv", index=False)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=66)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional cap for feature extraction (default: full test set)",
    )
    p.add_argument("--tsne-pairs", type=int, default=3000)
    p.add_argument("--models", default="DGCNN,CALM-Net", help="Comma-separated keys from MODELS")
    p.add_argument("--runs-root", default="runs", help="Root dir (under repo) holding the checkpoint folders")
    p.add_argument("--out-dir", default=None, help="Override output directory (default results/curvembed_mechanism)")
    p.add_argument("--skip-knockout", action="store_true")
    p.add_argument("--skip-tsne", action="store_true")
    return p.parse_args()


def main():
    global OUT_DIR, PRED_OUT, GPU_LOG
    args = parse_args()
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
        PRED_OUT = OUT_DIR / "predictions"
        GPU_LOG = OUT_DIR / "gpu_log.txt"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_OUT.mkdir(parents=True, exist_ok=True)
    log_gpu_state(GPU_LOG, "start")
    set_seed(args.seed)

    keys = [m.strip() for m in args.models.split(",") if m.strip()]
    feat_rows = []
    cached = {}
    pred_frames = {}
    knockout = {}
    weight_stats = {}

    for key in keys:
        spec = MODELS[key]
        print(f"\n[features] {spec['display']}")
        cfg_path = (
            REPO_ROOT / "configs_reid" / "reid_nuscenes_pts" / "testing" / f"{spec['config']}.py"
        )
        cfg, _, loader = build_test_loader(
            str(cfg_path), spec["load_dims"], args.seed, args.batch_size, max_pairs=args.max_pairs
        )
        model = load_reid_model(cfg, spec, runs_root=args.runs_root)
        feats = collect_features(model, loader, spec, knockout_curv=False)
        summary = summarize_features(spec["display"], feats)
        print(json.dumps(summary, indent=2))
        feat_rows.append(summary)
        cached[key] = feats

        df = predictions_to_df(feats)
        df.to_csv(PRED_OUT / f"{spec['slug']}.csv", index=False)
        pred_frames[spec["display"]] = df

        if spec["has_curv"]:
            weight_stats = curv_channel_weight_stats(model)
            print("[weights]", weight_stats)
            if not args.skip_knockout:
                print("\n[knockout] CALM-Net with CurvEmbed zeroed at inference")
                _, _, loader_ko = build_test_loader(
                    str(cfg_path), spec["load_dims"], args.seed, args.batch_size,
                    max_pairs=args.max_pairs,
                )
                feats_ko = collect_features(model, loader_ko, spec, knockout_curv=True)
                ko = summarize_features(spec["display"] + " (CurvEmbed knockout)", feats_ko)
                knockout = {
                    "model": ko["model"],
                    "n_pairs": ko["n_pairs"],
                    "acc": ko["acc"],
                    "score_margin": ko["score_margin"],
                    "embed_cos_gap": ko["embed_cos_gap"],
                }

        del model
        torch.cuda.empty_cache()

    csv_margins = score_margin_table(pred_frames)
    print("\n" + csv_margins.to_string(index=False))

    if knockout:
        if MODELS["CALM-Net"]["display"] in pred_frames:
            knockout["reference_calm_acc"] = float(
                csv_margins.loc[
                    csv_margins["model"] == MODELS["CALM-Net"]["display"], "acc"
                ].iloc[0]
            )
        if MODELS["DGCNN"]["display"] in pred_frames:
            knockout["reference_dgcnn_acc"] = float(
                csv_margins.loc[
                    csv_margins["model"] == MODELS["DGCNN"]["display"], "acc"
                ].iloc[0]
            )

    if not args.skip_tsne and "DGCNN" in cached and "CALM-Net" in cached:
        print("\n[tsne] DGCNN vs CALM-Net")
        make_tsne_figure(
            cached["DGCNN"], MODELS["DGCNN"]["display"],
            cached["CALM-Net"], MODELS["CALM-Net"]["display"],
            OUT_DIR / "tsne_pair_embeddings.png",
            seed=args.seed, n_plot=args.tsne_pairs,
        )

    write_markdown(OUT_DIR, csv_margins, feat_rows, knockout, weight_stats)
    log_gpu_state(GPU_LOG, "end")
    print(f"\nWrote results under {OUT_DIR}")


if __name__ == "__main__":
    main()
