#!/usr/bin/env python3
"""Parameter accounting: encoder, matching head (RTMM cross-attention + MLP), auxiliary training heads."""
import json, os, sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO_ROOT)); os.chdir(REPO_ROOT)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from mmengine.config import Config
from mmdet3d.models import build_model
MODELS = [("PointNet", "pointnet"), ("PointNeXt", "pointnext"), ("DGCNN", "dgcnn"), ("DeepGCN", "deepgcn"), ("Point Transformer", "pointtransformer"), ("CALM-Net", "mpfan")]
def n(m): return sum(p.numel() for p in m.parameters()) / 1e6 if m is not None else 0.0
out = {}
for name, slug in MODELS:
    cfg = Config.fromfile(f"configs_reid/reid_nuscenes_pts/testing/testing_{slug}.py"); m = build_model(cfg.model)
    enc = n(m.backbone) + n(m.downsample); match = n(m.match_head) + n(m.cross_stage1) + n(m.cross_stage2) + n(m.local_stage1) + n(m.local_stage2)
    aux = n(m.cls_head) + n(m.fp_head) + n(m.shape_head); total = n(m)
    out[name] = dict(encoder_M=enc, match_head_M=match, inference_M=enc + match, aux_training_heads_M=aux, total_M=total)
    print(f"{name:18s} encoder {enc:7.3f}  match {match:6.3f}  inference {enc+match:7.3f}  aux {aux:8.2f}  total {total:8.2f}")
json.dump(out, open(REPO_ROOT / "revision/results/v3/tables/params.json", "w"), indent=1)
