#!/usr/bin/env python3
"""Deterministic test-set evaluation that writes per-pair predictions.

One evaluation path for every table and analysis of the revision, so that the
numbers quoted in different sections come from the same inputs:

  * the 26,666 test pairs are fixed by the dataset (validation_seed=0);
  * FPS is initialised at the point farthest from the observation centroid, so
    every model sees byte-identical inputs (no evaluation-time randomness);
  * cuDNN is run in deterministic mode.

Extras used by individual analyses:
  --num-points N          evaluate at N input points per observation (FPS from the
                          full observation; observations with fewer than N points
                          are padded by deterministic point duplication);
  --recompute-eigen       recompute the k=10 covariance eigenvalues on the
                          subsampled points instead of using the precomputed ones;
  --knockout MODE         CALM-Net only: zero / mean / shuffle the CurvEmbed input
                          at inference (all weights unchanged).

Run inside the docker image, e.g.
  ANALYSIS_GPU=3 python tools/eval_reid_predictions.py \
      --run-dir revision/runs/revision66_261008_015120_mpfan --tag calm_net_s66
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

_gpu = os.environ.get("ANALYSIS_GPU")
if _gpu is not None and os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "", _gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpu

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmengine.config import Config  # noqa: E402

from mmdet.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
import mmdet3d.datasets.reidentification_base as reid_base  # noqa: E402
from tools.train import apply_dataset_overrides  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "revision" / "results" / "v3" / "predictions"
IDX_TO_NAME = {0: "car", 1: "truck", 3: "bus", 4: "trailer", 6: "motorcycle", 8: "pedestrian"}

# ---------------------------------------------------------------------------------
# Deterministic subsampling (patched into the dataset module before workers fork)
# ---------------------------------------------------------------------------------
_EVAL = dict(num_points=128, recompute_eigen=False, knn=10, dup_seed=0)


def recompute_eigenvalues(xyz: np.ndarray, k: int) -> np.ndarray:
    """Ordered covariance eigenvalues of the k-NN neighbourhood (self included,
    unbiased k-1 divisor), i.e. the quantity stored in pts_xyz_eigen_10.bin."""
    n = xyz.shape[0]
    k = int(min(k, n))
    d2 = ((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
    nb = xyz[idx]                                            # (N, k, 3)
    c = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", c, c) / max(k - 1, 1)
    ev = np.linalg.eigvalsh(cov.astype(np.float64))          # ascending
    ev = np.clip(ev[:, ::-1], 0.0, None).astype(np.float32)  # descending
    return ev


def deterministic_fps(points: np.ndarray, npoint: int) -> np.ndarray:
    """FPS seeded at the point farthest from the centroid; optional eigen recompute."""
    points = np.asarray(points, dtype=np.float32)
    n = points.shape[0]
    xyz = points[:, :3]
    if n < npoint:
        rng = np.random.RandomState(_EVAL["dup_seed"] + n)
        extra = rng.randint(0, n, size=npoint - n)
        sel = np.concatenate([points, points[extra]], axis=0)
    elif n == npoint:
        sel = points
    else:
        start = int(np.argmax(((xyz - xyz.mean(axis=0)) ** 2).sum(-1)))
        dists = np.full(n, np.inf, dtype=np.float64)
        idx = np.empty(npoint, dtype=np.int64)
        last = start
        for i in range(npoint):
            idx[i] = last
            d = ((xyz - xyz[last]) ** 2).sum(-1)
            dists = np.minimum(dists, d)
            last = int(np.argmax(dists))
        sel = points[idx]
    if _EVAL["recompute_eigen"]:
        ev = recompute_eigenvalues(sel[:, :3].astype(np.float64), _EVAL["knn"])
        sel = np.concatenate([sel[:, :3], ev], axis=1)
    return sel


reid_base.fps_or_interpolate = deterministic_fps


# ---------------------------------------------------------------------------------
# Run-directory introspection
# ---------------------------------------------------------------------------------
def load_run_config(run_dir: Path) -> dict:
    with open(run_dir / "configs.yaml") as fh:
        return yaml.load(fh, Loader=yaml.UnsafeLoader)


def find_checkpoint(run_dir: Path) -> Path:
    cands = glob.glob(str(run_dir / "best_val_match_acc_epoch_*.pth"))
    if not cands:
        raise FileNotFoundError(f"no best_val_match_acc checkpoint in {run_dir}")
    cands.sort(key=lambda p: int(re.search(r"epoch_(\d+)", p).group(1)))
    return Path(cands[-1])


def config_slug(run_dir: Path, run_cfg: dict) -> str:
    name = run_dir.name.lower()
    m = re.search(r"mpfan_strong_[a-z0-9_]+", name)
    if m:
        return m.group(0)
    for key in ("pointtransformer", "pointnext", "pointnet", "deepgcn", "dgcnn", "spotr", "mpfan"):
        if key in name:
            slug = key
            if f"{key}_ed" in name:
                slug += "_ed"
            elif f"{key}_6c" in name:
                slug += "_6c"
            return slug
    btype = run_cfg["model"]["backbone"]["type"]
    return {"DGCNN": "dgcnn", "PointNet": "pointnet", "PointNeXt": "pointnext",
            "DeepGCN": "deepgcn", "PointTransformerBackbone": "pointtransformer"}.get(btype, "mpfan")


def build_cfg(run_dir: Path, args) -> tuple[Config, int]:
    run_cfg = load_run_config(run_dir)
    slug = args.config_slug or config_slug(run_dir, run_cfg)
    cfg_path = REPO_ROOT / "configs_reid" / "reid_nuscenes_pts" / "testing" / f"testing_{slug}.py"
    cfg = Config.fromfile(str(cfg_path))
    # Use exactly the backbone the checkpoint was trained with.
    cfg.model.backbone = run_cfg["model"]["backbone"]
    load_dims = int(run_cfg.get("load_dims", [3])[0])
    if args.load_dims:
        load_dims = args.load_dims
    apply_dataset_overrides(cfg, load_dims, "fps")
    for split in ("val", "test"):
        cfg.data[split].subsample_sparse = args.num_points
    if args.num_points != 128:
        n = args.num_points
        cfg.model.numpoints = [n, max(n // 2, 1), max(n // 4, 1)]
    cfg.seed = args.seed
    return cfg, load_dims


# ---------------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------------
def pair_table(dataset) -> pd.DataFrame:
    infos = dataset.sparse_loader.obj_infos
    rows = []
    for s in dataset.val_positives:
        rows.append(dict(pair_id=f"POS_{s['tok']}_{s['o1']}_{s['o2']}", kind="POS",
                         tok1=s["tok"], frame1=int(s["o1"]), tok2=s["tok"], frame2=int(s["o2"]),
                         cls1=int(s["cls"]), cls2=int(s["cls"]),
                         npts1=int(infos[s["tok"]]["num_pts"][int(s["o1"])]),
                         npts2=int(infos[s["tok"]]["num_pts"][int(s["o2"])])))
    for s in dataset.val_negatives:
        rows.append(dict(pair_id=f"NEG_{s['tok1']}_{s['o1']}_{s['tok2']}_{s['o2']}", kind="NEG",
                         tok1=s["tok1"], frame1=int(s["o1"]), tok2=s["tok2"], frame2=int(s["o2"]),
                         cls1=int(s["cls1"]), cls2=int(s["cls2"]),
                         npts1=int(infos[s["tok1"]]["num_pts"][int(s["o1"])]),
                         npts2=int(infos[s["tok2"]]["num_pts"][int(s["o2"])])))
    return pd.DataFrame(rows)


def unwrap(batch, key):
    v = batch[key]
    if hasattr(v, "data"):
        v = v.data
    if isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple)):
        v = v[0]
    return [t.cuda(non_blocking=True) for t in v]


KEYS = ("sparse_1", "sparse_2", "label_1", "label_2", "id_1", "id_2", "size_1", "size_2", "vis_1", "vis_2")


# ---------------------------------------------------------------------------------
# CurvEmbed knockouts (CALM-Net only)
# ---------------------------------------------------------------------------------
def install_knockout(model, mode: str, loader, gen_seed: int = 0):
    bb = model.backbone
    if not hasattr(bb, "sub3_ED"):
        raise RuntimeError("knockout requested but the backbone has no CurvEmbed branch")
    orig_forward = bb.sub3_ED.forward
    gen = torch.Generator(device="cuda")
    gen.manual_seed(gen_seed)

    if mode == "zero":
        def fwd(xyz, eig):
            return torch.zeros_like(orig_forward(xyz, eig))
    elif mode == "mean":
        # dataset-mean CurvEmbed output (over all test points), computed with the trained branch
        tot, cnt = None, 0
        with torch.no_grad():
            for batch in loader:
                for key in ("sparse_1", "sparse_2"):
                    pc = torch.stack(unwrap(batch, key), 0)
                    out = orig_forward(pc[..., :3].contiguous(), pc[..., 3:].contiguous())  # (B,N,C)
                    s = out.sum(dim=(0, 1))
                    tot = s if tot is None else tot + s
                    cnt += out.shape[0] * out.shape[1]
        mean_vec = (tot / cnt).view(1, 1, -1)
        print(f"[knockout:mean] mean CurvEmbed vector computed over {cnt} points")

        def fwd(xyz, eig):
            return mean_vec.expand(xyz.shape[0], xyz.shape[1], -1).contiguous()
    elif mode == "shuffle":
        def fwd(xyz, eig):
            B, N, _ = eig.shape
            perm = torch.argsort(torch.rand(B, N, device=eig.device, generator=gen), dim=1)
            eig = torch.gather(eig, 1, perm.unsqueeze(-1).expand_as(eig))
            return orig_forward(xyz, eig)
    else:
        raise ValueError(mode)
    bb.sub3_ED.forward = fwd


# ---------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------
def f1_pos_neg(pred, gt):
    pred = pred.astype(float)
    gt = gt.astype(float)
    pos, neg = gt == 1, gt == 0
    rp = pred[pos].sum() / (gt[pos].sum() + 1e-6)
    pp = pred[pos].sum() / (pred.sum() + 1e-6)
    rn = (1 - pred[neg]).sum() / ((1 - gt[neg]).sum() + 1e-6)
    pn = (1 - pred[neg]).sum() / ((1 - pred).sum() + 1e-6)
    return float(2 * pp * rp / (pp + rp + 1e-6)), float(2 * pn * rn / (pn + rn + 1e-6))


def compute_metrics(df: pd.DataFrame) -> dict:
    gt = df["gt"].values.astype(int)
    pred = df["pred"].values.astype(int)
    f1p, f1n = f1_pos_neg(pred, gt)
    out = dict(acc=float((pred == gt).mean()), f1_pos=f1p, f1_neg=f1n, n_pairs=int(len(df)))
    correct = pred == gt
    for idx, name in IDX_TO_NAME.items():
        m = df["cls1"].values == idx
        if m.any():
            out[f"acc_{name}"] = float(correct[m].mean())
            out[f"n_{name}"] = int(m.sum())
    m = np.maximum(df["cls1"].values, df["cls2"].values) >= 10   # pairs involving an FP/unlabeled object
    if m.any():
        out["acc_unl"] = float(correct[m].mean())
        out["n_unl"] = int(m.sum())
    out["macro_acc_6cls"] = float(np.mean([out[f"acc_{n}"] for n in IDX_TO_NAME.values() if f"acc_{n}" in out]))
    return out


# ---------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--checkpoint", default=None, help="override checkpoint path")
    ap.add_argument("--config-slug", default=None)
    ap.add_argument("--load-dims", type=int, default=None, choices=[3, 6])
    ap.add_argument("--tag", default=None, help="output file stem (default: run-dir name)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--num-points", type=int, default=128)
    ap.add_argument("--recompute-eigen", action="store_true")
    ap.add_argument("--knockout", default=None, choices=["zero", "mean", "shuffle"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: evaluate only the first N pairs")
    ap.add_argument("--save-embed", action="store_true", help="also save pooled observation embeddings (.npz)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    tag = args.tag or run_dir.name
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{tag}.csv"
    if out_csv.exists() and not args.force:
        print(f"[skip] {out_csv} exists")
        return

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    _EVAL.update(num_points=args.num_points, recompute_eigen=args.recompute_eigen)

    cfg, load_dims = build_cfg(run_dir, args)
    ckpt = Path(args.checkpoint) if args.checkpoint else find_checkpoint(run_dir)
    print(f"[eval] run={run_dir.name} ckpt={ckpt.name} backbone={dict(cfg.model.backbone)} "
          f"load_dims={load_dims} N={args.num_points} recompute_eigen={args.recompute_eigen} knockout={args.knockout}")

    t0 = time.time()
    dataset = build_dataset(cfg.data.test, dict(test_mode=True))
    meta = pair_table(dataset)
    if args.limit:
        from torch.utils.data import Subset
        dataset = Subset(dataset, list(range(args.limit)))
        meta = meta.iloc[: args.limit].reset_index(drop=True)
    loader = build_dataloader(dataset, samples_per_gpu=args.batch_size, workers_per_gpu=args.workers,
                              num_gpus=1, dist=False, shuffle=False, seed=args.seed,
                              persistent_workers=False, prefetch_factor=2)

    model = build_model(cfg.model)
    model.init_weights()
    load_checkpoint(model, str(ckpt), map_location="cpu")
    model = model.cuda().eval()
    if args.knockout:
        install_knockout(model, args.knockout, loader, gen_seed=args.seed)

    logits, gts, classes, npts, embeds = [], [], [], [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            kw = {k: unwrap(batch, k) for k in KEYS}
            res = model.forward_test(**kw)[0]
            logits.append(res["val_match_preds"].float().cpu().numpy())
            gts.append(res["val_match_gt"].float().cpu().numpy())
            classes.append(res["match_classes"].cpu().numpy())
            npts.append(res["num_points"].cpu().numpy())
            if args.save_embed:
                embeds.append(res["val_embed"].float().cpu().numpy())
            if i % 20 == 0:
                print(f"  batch {i}/{len(loader)}  {time.time()-t0:.0f}s", flush=True)

    logits = np.concatenate(logits)
    gts = np.concatenate(gts).astype(int)
    classes = np.concatenate(classes)
    if len(logits) != len(meta):
        raise RuntimeError(f"{len(logits)} predictions vs {len(meta)} pairs")
    # sanity: the dataset order must match our metadata table
    assert (classes[:, 0] == meta.cls1.values).all() and (classes[:, 1] == meta.cls2.values).all(), "class mismatch"
    exp_gt = (meta.kind.values == "POS").astype(int)
    assert (gts == exp_gt).all(), "ground-truth order mismatch"

    prob = 1.0 / (1.0 + np.exp(-logits))
    df = meta.copy()
    df["gt"] = gts
    df["logit"] = logits
    df["prob"] = prob
    df["pred"] = (prob >= 0.5).astype(int)
    df.to_csv(out_csv, index=False)

    metrics = compute_metrics(df)
    metrics.update(run_dir=str(run_dir), checkpoint=str(ckpt), backbone=dict(cfg.model.backbone),
                   load_dims=load_dims, num_points=args.num_points, recompute_eigen=args.recompute_eigen,
                   knockout=args.knockout, numpoints_hierarchy=list(cfg.model.numpoints),
                   eval_seconds=round(time.time() - t0, 1))
    with open(out_dir / f"{tag}_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    if args.save_embed:
        np.savez_compressed(out_dir / f"{tag}_embed.npz", embed=np.concatenate(embeds))
    print(json.dumps({k: v for k, v in metrics.items() if k.startswith(("acc", "f1", "macro", "n_pairs"))}, indent=1))
    print(f"[done] {out_csv}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
