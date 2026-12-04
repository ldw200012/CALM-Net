#!/usr/bin/env python3
"""Latency / parameter breakdown of CALM-Net vs DGCNN (Reviewer 2, comment 3).

Reports, for batch size 1 and N in {128, 256}:
  * encoder-only vs. full (encoder + RTMM head) latency,
  * per-branch latency inside the CALM-Net encoder (PT, DGCNN+projection,
    PT-DGCNN fusion convs, CurvEmbed + SE gate + final mixer),
  * cost of the local covariance spectrum (k-NN + 3x3 eigendecomposition) on GPU,
  * parameter counts split into encoder / RTMM head,
  * FP16 (autocast) latency of the full model.
Timing: CUDA events, median of ITERS after WARMUP, cuDNN benchmark on.

  ANALYSIS_GPU=3 python tools/benchmark_breakdown.py
"""
import json, os, sys, time
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO_ROOT)); os.chdir(REPO_ROOT)
_gpu = os.environ.get("ANALYSIS_GPU")
if _gpu is not None: os.environ["CUDA_VISIBLE_DEVICES"] = _gpu
import numpy as np, torch, torch.nn.functional as F
from mmengine.config import Config
from mmdet3d.models import build_model
from tools.benchmark_complexity import make_batch

WARMUP, ITERS = 100, 200
OUT = REPO_ROOT / "revision/results/v3/tables/latency_breakdown.json"


def timeit(fn, warmup=WARMUP, iters=ITERS):
    with torch.no_grad():
        for _ in range(warmup): fn()
        torch.cuda.synchronize(); ts = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts) // 2]


def build(slug):
    cfg = Config.fromfile(f"configs_reid/reid_nuscenes_pts/testing/testing_{slug}.py")
    m = build_model(cfg.model); m.init_weights(); return m.cuda().eval()


def nparams(mod): return sum(p.numel() for p in mod.parameters()) / 1e6


def gpu_eigen(xyz, k=10):
    d = torch.cdist(xyz, xyz); idx = d.topk(k, dim=-1, largest=False)[1]
    B, N, _ = xyz.shape; bi = torch.arange(B, device=xyz.device).view(B, 1, 1).expand(B, N, k)
    nb = xyz[bi, idx]; c = nb - nb.mean(2, keepdim=True)
    cov = c.transpose(-1, -2) @ c / (k - 1)
    return torch.linalg.eigvalsh(cov).flip(-1)


def main():
    torch.backends.cudnn.benchmark = True
    dev = torch.cuda.current_device(); res = dict(gpu=torch.cuda.get_device_name(dev), warmup=WARMUP, iters=ITERS)
    calm, dg = build("mpfan"), build("dgcnn")
    res["params_M"] = dict(
        calm_total=nparams(calm), calm_encoder=nparams(calm.backbone),
        calm_pt=nparams(calm.backbone.sub1_SA),
        calm_dgcnn=nparams(calm.backbone.sub2_DG) + sum(nparams(getattr(calm.backbone, n)) for n in ["DG_conv1","DG_conv2","DG_conv3","DG_bn1","DG_bn2","DG_bn3"]),
        calm_fusion=sum(nparams(getattr(calm.backbone, n)) for n in ["conv1","conv2","bn1","bn2"]),
        calm_curv=nparams(calm.backbone.sub3_ED) + nparams(calm.backbone.gate) + nparams(calm.backbone.conv_final) + nparams(calm.backbone.bn_final),
        calm_head=nparams(calm) - nparams(calm.backbone),
        calm_match_head=nparams(calm.match_head) + nparams(calm.cross_stage1) + nparams(calm.cross_stage2),
        calm_aux_heads=nparams(calm.cls_head) + nparams(calm.fp_head) + nparams(calm.shape_head),
        dgcnn_total=nparams(dg), dgcnn_encoder=nparams(dg.backbone) + nparams(dg.downsample), dgcnn_head=nparams(dg) - nparams(dg.backbone) - nparams(dg.downsample),
        dgcnn_match_head=nparams(dg.match_head) + nparams(dg.cross_stage1) + nparams(dg.cross_stage2),
    )
    for N in (128, 256):
        r = {}
        bc, _ = make_batch(1, N, 6, dev); bd, _ = make_batch(1, N, 3, dev)
        # make eigen channels plausible (positive, decreasing)
        for key in ("sparse_1", "sparse_2"):
            for t in bc[key]:
                t[:, 3:] = t[:, 3:].abs().sort(dim=-1, descending=True)[0] * 1e-2
        r["calm_full_ms"] = timeit(lambda: calm(return_loss=False, **bc))
        r["dgcnn_full_ms"] = timeit(lambda: dg(return_loss=False, **bd))
        pc = torch.cat([torch.stack(bc["sparse_1"]), torch.stack(bc["sparse_2"])], 0)  # (2,N,6) = one pair
        pd3 = torch.cat([torch.stack(bd["sparse_1"]), torch.stack(bd["sparse_2"])], 0)
        bb = calm.backbone; npts = calm.numpoints
        xyz = pc[..., :3].contiguous(); eig = pc[..., 3:].contiguous()
        r["calm_encoder_ms"] = timeit(lambda: bb(pc, npts))
        r["calm_pt_branch_ms"] = timeit(lambda: bb.sub1_SA(xyz, npts))
        def dg_branch():
            _, h2 = bb.sub2_DG(xyz.permute(0, 2, 1), npts)
            h2 = F.relu(bb.DG_bn1(bb.DG_conv1(h2))); h2 = F.relu(bb.DG_bn2(bb.DG_conv2(h2))); return F.relu(bb.DG_bn3(bb.DG_conv3(h2)))
        r["calm_dgcnn_branch_ms"] = timeit(dg_branch)
        with torch.no_grad():
            _, h1 = bb.sub1_SA(xyz, npts); h2 = dg_branch(); f = torch.cat((h1, h2), 1)
        def fusion():
            f_ = F.relu(bb.bn1(bb.conv1(f))); return F.relu(bb.bn2(bb.conv2(f_)))
        r["calm_fusion_convs_ms"] = timeit(fusion)
        with torch.no_grad(): f_ = fusion()
        def curv_path():
            e = bb.sub3_ED(xyz, eig).permute(0, 2, 1); z = torch.cat((f_, e), 1)
            w = bb.gate(z.mean(-1)).unsqueeze(-1); return F.relu(bb.bn_final(bb.conv_final(z * w))) + f_
        r["calm_curv_gate_mixer_ms"] = timeit(curv_path)
        r["calm_curvembed_mlp_only_ms"] = timeit(lambda: bb.sub3_ED(xyz, eig))
        with torch.no_grad(): _, z_ = bb(pc, npts); x1, x2, h1_, h2_ = xyz[:1], xyz[1:], z_[:1], z_[1:]
        def head():
            mi, _, _ = calm.xcorr_eff(h1_, x1, h2_, x2); return calm.match_head(calm.get_pooled_feats(mi))
        r["calm_rtmm_head_ms"] = timeit(head)
        r["dgcnn_encoder_ms"] = timeit(lambda: dg.siamese_forward(pd3[:1], pd3[1:]))
        with torch.no_grad(): dx1, dx2, dh1, dh2 = dg.siamese_forward(pd3[:1], pd3[1:])
        def dhead():
            mi, _, _ = dg.xcorr_eff(dh1, dx1, dh2, dx2); return dg.match_head(dg.get_pooled_feats(mi))
        r["dgcnn_rtmm_head_ms"] = timeit(dhead)
        r["eigen_gpu_ms_per_pair"] = timeit(lambda: gpu_eigen(xyz))
        xyz_np = xyz[0].cpu().numpy().astype(np.float64)
        from tools.eval_reid_predictions import recompute_eigenvalues
        t0 = time.time(); [recompute_eigenvalues(xyz_np, 10) for _ in range(50)]; r["eigen_cpu_numpy_ms_per_obs"] = (time.time() - t0) / 50 * 1e3
        with torch.cuda.amp.autocast():
            r["calm_full_fp16_ms"] = timeit(lambda: calm(return_loss=False, **bc))
            r["dgcnn_full_fp16_ms"] = timeit(lambda: dg(return_loss=False, **bd))
        res[f"N{N}"] = r
        print(N, json.dumps(r, indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(OUT, "w"), indent=1)
    print("params", json.dumps(res["params_M"], indent=1)); print("wrote", OUT)


if __name__ == "__main__":
    main()
