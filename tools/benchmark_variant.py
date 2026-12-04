#!/usr/bin/env python3
"""Time full-model inference (encoder + RTMM head) of CALM-Net variants built from testing configs.

  ANALYSIS_GPU=2 python tools/benchmark_variant.py --slugs mpfan_strong_abl_dg_curv dgcnn mpfan
Outputs revision/results/v3/tables/latency_variants.json (median of ITERS CUDA-event timings).
"""
import argparse, json, os, sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO_ROOT)); os.chdir(REPO_ROOT)
_gpu = os.environ.get("ANALYSIS_GPU")
if _gpu is not None: os.environ["CUDA_VISIBLE_DEVICES"] = _gpu
import torch
from mmengine.config import Config
from mmdet3d.models import build_model
from tools.benchmark_complexity import make_batch
from tools.benchmark_breakdown import timeit, nparams

OUT = REPO_ROOT / "revision/results/v3/tables/latency_variants.json"
LOAD_DIMS = {"dgcnn": 3, "pointtransformer": 3}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--slugs", nargs="+", required=True); ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8])
    a = ap.parse_args(); torch.backends.cudnn.benchmark = True; dev = torch.cuda.current_device()
    res = json.load(open(OUT)) if OUT.exists() else {}
    res["gpu"] = torch.cuda.get_device_name(dev)
    for slug in a.slugs:
        cfg = Config.fromfile(f"configs_reid/reid_nuscenes_pts/testing/testing_{slug}.py")
        m = build_model(cfg.model); m.init_weights(); m = m.cuda().eval()
        aux = sum(nparams(getattr(m, n)) for n in ["cls_head", "fp_head", "shape_head"] if hasattr(m, n))
        r = dict(params_total_M=nparams(m), params_inference_M=nparams(m) - aux)
        ld = LOAD_DIMS.get(slug, 6)
        for N in (128, 256):
            for bs in a.batch_sizes:
                b, _ = make_batch(bs, N, ld, dev)
                if ld == 6:
                    for key in ("sparse_1", "sparse_2"):
                        for t in b[key]: t[:, 3:] = t[:, 3:].abs().sort(dim=-1, descending=True)[0] * 1e-2
                r[f"N{N}_bs{bs}_ms"] = timeit(lambda: m(return_loss=False, **b))
        res[slug] = r; print(slug, json.dumps(r)); del m; torch.cuda.empty_cache()
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
