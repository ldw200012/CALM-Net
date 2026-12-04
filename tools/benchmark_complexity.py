#!/usr/bin/env python3
"""Benchmark Re-ID model complexity: params, batch latency, throughput."""

import argparse
from pathlib import Path

import torch
from mmengine.config import Config

from mmdet3d.models import build_model

REPO_ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    ("PointNet", "pointnet", 3, None),
    ("PointNeXt", "pointnext", 3, None),
    ("DGCNN", "dgcnn", 3, None),
    ("DeepGCN", "deepgcn", 3, None),
    ("Point Transformer", "pointtransformer", 3, None),
    ("CALM-Net", "mpfan", 6, "ED_DualReID_Strong"),
]

BATCH_SIZES = [1, 2, 4, 8]
NUM_POINTS = [128, 256]
WARMUP = 100
ITERS = 200


def count_params_m(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def build_reid_model(config_slug, load_dims, backbone_type=None):
    cfg_path = (
        REPO_ROOT
        / "configs_reid"
        / "reid_nuscenes_pts"
        / "testing"
        / f"testing_{config_slug}.py"
    )
    cfg = Config.fromfile(str(cfg_path))
    if backbone_type is not None:
        if backbone_type == "ED_DualReID":
            cfg.model.backbone = dict(type=backbone_type, ED_conv_out=4)
        else:
            cfg.model.backbone = dict(type=backbone_type)
    model = build_model(cfg.model)
    model.init_weights()
    model.eval()
    return model.cuda()


def make_batch(batch_size, num_points, load_dims, device, buffers=None):
    if buffers is None:
        sparse_1 = [
            torch.randn(num_points, load_dims, device=device) for _ in range(batch_size)
        ]
        sparse_2 = [
            torch.randn(num_points, load_dims, device=device) for _ in range(batch_size)
        ]
    else:
        sparse_1, sparse_2 = buffers
        for i in range(batch_size):
            sparse_1[i].normal_()
            sparse_2[i].normal_()

    label_1 = [torch.tensor([0], device=device) for _ in range(batch_size)]
    label_2 = [torch.tensor([0], device=device) for _ in range(batch_size)]
    id_1 = [torch.tensor([i], device=device) for i in range(batch_size)]
    id_2 = [torch.tensor([i], device=device) for i in range(batch_size)]
    size_1 = [torch.tensor([num_points], device=device) for _ in range(batch_size)]
    size_2 = [torch.tensor([num_points], device=device) for _ in range(batch_size)]
    vis_1 = [torch.tensor([0], device=device) for _ in range(batch_size)]
    vis_2 = [torch.tensor([0], device=device) for _ in range(batch_size)]
    batch = dict(
        sparse_1=sparse_1,
        sparse_2=sparse_2,
        label_1=label_1,
        label_2=label_2,
        id_1=id_1,
        id_2=id_2,
        size_1=size_1,
        size_2=size_2,
        vis_1=vis_1,
        vis_2=vis_2,
    )
    return batch, (sparse_1, sparse_2)


@torch.no_grad()
def benchmark_forward(model, batch, warmup=WARMUP, iters=ITERS):
    # Phase 1: warmup (excluded from timing)
    for _ in range(warmup):
        model(return_loss=False, **batch)
    torch.cuda.synchronize()

    # Phase 2: per-iteration GPU timing via CUDA events (warmup excluded)
    timings_ms = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        model(return_loss=False, **batch)
        end.record()
        torch.cuda.synchronize()
        timings_ms.append(start.elapsed_time(end))

    timings_ms.sort()
    median_ms = timings_ms[len(timings_ms) // 2]
    batch_size = len(batch["sparse_1"])
    return median_ms, batch_size / (median_ms / 1000.0), timings_ms


def fmt_table_value(latencies, throughputs):
    lat = " / ".join(f"{x:.2f}" for x in latencies)
    thr = " / ".join(f"{x:.2f}" for x in throughputs)
    return lat, thr


def check_monotonic(latencies, label):
    ok = all(latencies[i] <= latencies[i + 1] for i in range(len(latencies) - 1))
    if not ok:
        print(f"  [warn] non-monotonic batch latency for {label}: "
              + " / ".join(f"{x:.2f}" for x in latencies))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--markdown",
        type=Path,
        default=REPO_ROOT / "runs" / "complexity_benchmark.md",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of display names to benchmark (default: all)",
    )
    args = parser.parse_args()
    models = [m for m in MODELS if args.models is None or m[0] in args.models]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for complexity benchmark")

    torch.backends.cudnn.benchmark = True
    device = torch.cuda.current_device()
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(
        f"Timing: CUDA events, median of {ITERS} iters "
        f"(after {WARMUP} warmup iters, excluded from timing)\n"
    )

    lines = [
        "# Complexity Benchmark Verification",
        "",
        f"GPU: {torch.cuda.get_device_name(device)}",
        f"Timing: CUDA events, median of {ITERS} timed iters; "
        f"{WARMUP} warmup iters excluded",
        "cuDNN benchmark mode: enabled",
        "",
        "Batch latency = wall-clock GPU time to process the full batch.",
        "Throughput = batch_size / batch_latency.",
        "",
        "| Model | # Points | Params (M) | Latency (ms) [1/2/4/8] | Throughput (pairs/s) [1/2/4/8] |",
        "| --- | ---: | ---: | --- | --- |",
    ]

    for display_name, config_slug, load_dims, backbone_type in models:
        print(f"=== {display_name} ===")
        model = build_reid_model(config_slug, load_dims, backbone_type)
        params_m = count_params_m(model)

        for num_points in NUM_POINTS:
            latencies = []
            throughputs = []
            for batch_size in BATCH_SIZES:
                buffers = (
                    [
                        torch.empty(num_points, load_dims, device=f"cuda:{device}")
                        for _ in range(batch_size)
                    ],
                    [
                        torch.empty(num_points, load_dims, device=f"cuda:{device}")
                        for _ in range(batch_size)
                    ],
                )
                batch, _ = make_batch(
                    batch_size, num_points, load_dims, device, buffers=buffers
                )
                latency_ms, throughput, _ = benchmark_forward(model, batch)
                latencies.append(latency_ms)
                throughputs.append(throughput)
                per_pair = latency_ms / batch_size
                print(
                    f"  pts={num_points} bs={batch_size}: "
                    f"batch {latency_ms:.2f} ms, per-pair {per_pair:.2f} ms, "
                    f"{throughput:.2f} pairs/s"
                )

            check_monotonic(latencies, f"{display_name} @ {num_points} pts")
            lat_str, thr_str = fmt_table_value(latencies, throughputs)
            lines.append(
                f"| {display_name} | {num_points} | {params_m:.2f} | "
                f"{lat_str} | {thr_str} |"
            )
        del model
        torch.cuda.empty_cache()
        print()

    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text("\n".join(lines) + "\n")
    print(f"Saved report to {args.markdown}")


if __name__ == "__main__":
    main()
