#!/usr/bin/env python3
"""Branch-level feature statistics for the CurvEmbed mechanism analysis (R2.1).

For a run directory, iterates the deterministic test set (same inputs as
tools/eval_reid_predictions.py) and stores mean-pooled per-observation features
of every branch of the encoder, then computes:
  linear CKA / cosine between the PT and DGCNN branches, cosine between the
  fused PT-DGCNN feature and the CurvEmbed output, their L2-norm ratio, the SE
  gate weights of the two channel groups, the conv_final weight-norm split, and
  the size of the residual that CurvEmbed adds to the fused feature.

  ANALYSIS_GPU=3 python tools/revision_mechanism_stats.py --run-dir <dir> --tag calm_net_s66
"""
import argparse, json, os, sys, types
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO_ROOT)); os.chdir(REPO_ROOT)
_gpu = os.environ.get("ANALYSIS_GPU")
if _gpu is not None and os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "", _gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpu
import numpy as np, torch, torch.nn.functional as F
from mmcv.runner import load_checkpoint
from mmdet.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
import tools.eval_reid_predictions as E   # installs the deterministic FPS patch

OUT = REPO_ROOT / "revision/results/v3/mechanism"


def linear_cka(x, y):
    x = x - x.mean(0, keepdims=True); y = y - y.mean(0, keepdims=True)
    return float((x.T @ y).__pow__(2).sum() / (np.sqrt((x.T @ x).__pow__(2).sum() * (y.T @ y).__pow__(2).sum()) + 1e-12))


def cos_rows(a, b):
    return ((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8))


@torch.no_grad()
def internals(bb, pc, npts, knockout=None):
    xyz, eig = bb._break_up_pc(pc); out = {"xyz": xyz}
    if hasattr(bb, "forward_fusion"):            # ED_DualReID_Strong family
        br = []
        if bb.use_pt:
            _, h1 = bb.sub1_SA(pc if bb.direct_6c else xyz, npts); out["pt"] = h1; br.append(h1)
        if bb.use_dg:
            _, h2 = bb.sub2_DG((pc if bb.direct_6c else xyz).permute(0, 2, 1), npts)
            h2 = F.relu(bb.DG_bn1(bb.DG_conv1(h2))); h2 = F.relu(bb.DG_bn2(bb.DG_conv2(h2))); h2 = F.relu(bb.DG_bn3(bb.DG_conv3(h2)))
            out["dg"] = h2; br.append(h2)
        f = torch.cat(br, 1); f_ = F.relu(bb.bn1(bb.conv1(f))); f_ = F.relu(bb.bn2(bb.conv2(f_))); out["fused"] = f_
        if bb.use_curv:
            e = bb.sub3_ED(xyz, eig).permute(0, 2, 1)
            if knockout == "zero": e = torch.zeros_like(e)
            out["curv"] = e
            z = torch.cat((f_, e), 1); w = bb.gate(z.mean(-1)); out["gate"] = w
            z = z * w.unsqueeze(-1); out["final"] = F.relu(bb.bn_final(bb.conv_final(z))) + f_
        else:
            out["final"] = f_
    else:
        raise RuntimeError("unsupported backbone for internals()")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--batch-size", type=int, default=128); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--config-slug", default=None); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--knockout", default=None, choices=["zero"])
    args = ap.parse_args()
    a = types.SimpleNamespace(config_slug=args.config_slug, load_dims=None, num_points=128, seed=0)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; torch.manual_seed(0); np.random.seed(0)
    run_dir = Path(args.run_dir); cfg, _ = E.build_cfg(run_dir, a); ckpt = E.find_checkpoint(run_dir)
    dataset = build_dataset(cfg.data.test, dict(test_mode=True))
    if args.limit:
        from torch.utils.data import Subset; dataset = Subset(dataset, list(range(args.limit)))
    loader = build_dataloader(dataset, samples_per_gpu=args.batch_size, workers_per_gpu=args.workers, num_gpus=1,
                              dist=False, shuffle=False, seed=0, persistent_workers=False, prefetch_factor=2)
    model = build_model(cfg.model); model.init_weights(); load_checkpoint(model, str(ckpt), map_location="cpu"); model = model.cuda().eval()
    bb, npts = model.backbone, model.numpoints
    bags = {}
    with torch.no_grad():
        for batch in loader:
            s1 = torch.stack(E.unwrap(batch, "sparse_1")); s2 = torch.stack(E.unwrap(batch, "sparse_2")); b = s1.shape[0]
            if hasattr(bb, "forward_fusion"):
                pc = torch.cat([s1, s2], 0); o = internals(bb, pc, npts, knockout=args.knockout)
                for k, v in o.items():
                    if k == "xyz": continue
                    bags.setdefault(k, []).append((v.mean(-1) if v.dim() == 3 else v).cpu().numpy())
                xyz = o["xyz"] if "xyz" in o else pc[..., :3].contiguous()
                h1, h2, x1, x2 = o["final"][:b], o["final"][b:], xyz[:b], xyz[b:]
            else:  # plain backbone (e.g. DGCNN baseline): the model's own siamese path (includes the downsample MLP)
                x1, x2, h1, h2 = model.siamese_forward(s1, s2)
                bags.setdefault("final", []).append(torch.cat([h1, h2], 0).mean(-1).cpu().numpy())
            # RTMM pair representation z (max+avg pooled after symmetric cross-attention) and logit
            mi, _, _ = model.xcorr_eff(h1, x1, h2, x2); z = model.get_pooled_feats(mi)
            bags.setdefault("z_pair", []).append(z.cpu().numpy()); bags.setdefault("logit", []).append(model.match_head(z).squeeze(1).cpu().numpy())
            id1 = torch.cat(E.unwrap(batch, "id_1")); id2 = torch.cat(E.unwrap(batch, "id_2")); bags.setdefault("gt", []).append((id1 == id2).float().cpu().numpy())
    feats = {k: np.concatenate(v) for k, v in bags.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{args.tag}_features.npz", **feats)
    st = dict(tag=args.tag, run_dir=str(run_dir), n_obs=int(len(feats["final"])))
    if "pt" in feats and "dg" in feats:
        st["cka_pt_dg"] = linear_cka(feats["pt"], feats["dg"]); st["cos_pt_dg_mean"] = float(cos_rows(feats["pt"], feats["dg"]).mean())
    if "curv" in feats:
        st["curv_to_fused_l2_ratio"] = float((np.linalg.norm(feats["curv"], axis=1) / (np.linalg.norm(feats["fused"], axis=1) + 1e-8)).mean())
        st["cka_fused_curv"] = linear_cka(feats["fused"], feats["curv"])
        # how much of the curvature embedding is linearly predictable from the fused PT-DGCNN feature (ridge, 5-fold)
        X = feats["fused"] - feats["fused"].mean(0); Y = feats["curv"] - feats["curv"].mean(0); nn_ = len(X); idx = np.random.RandomState(0).permutation(nn_); r2 = []
        for f in range(5):
            te = idx[f::5]; tr = np.setdiff1d(idx, te); W = np.linalg.solve(X[tr].T @ X[tr] + 1e-3 * np.eye(X.shape[1]), X[tr].T @ Y[tr])
            res = Y[te] - X[te] @ W; r2.append(1 - (res ** 2).sum() / ((Y[te] - Y[tr].mean(0)) ** 2).sum())
        st["r2_curv_from_fused"] = float(np.mean(r2))
        if "pt" in feats: st["cka_curv_pt"] = linear_cka(feats["pt"], feats["curv"]); st["cka_curv_dg"] = linear_cka(feats["dg"], feats["curv"])
        g = feats["gate"]; nf = feats["fused"].shape[1]
        st["gate_mean_fused_channels"] = float(g[:, :nf].mean()); st["gate_mean_curv_channels"] = float(g[:, nf:].mean())
        W = bb.conv_final.weight.detach().cpu().numpy()[:, :, 0]
        wf, wc = float(np.linalg.norm(W[:, :nf])), float(np.linalg.norm(W[:, nf:]))
        st.update(conv_final_fused_w_l2=wf, conv_final_curv_w_l2=wc, conv_final_curv_w_fraction=wc / (wf + wc))
        resid = feats["final"] - feats["fused"]
        st["residual_to_fused_l2_ratio"] = float((np.linalg.norm(resid, axis=1) / (np.linalg.norm(feats["fused"], axis=1) + 1e-8)).mean())
        st["cos_final_fused_mean"] = float(cos_rows(feats["final"], feats["fused"]).mean())
        st["cka_final_fused"] = linear_cka(feats["final"], feats["fused"])
    json.dump(st, open(OUT / f"{args.tag}_stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
