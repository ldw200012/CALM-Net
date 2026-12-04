#!/usr/bin/env python3
"""Orchestrate major-revision review experiments (multi-seed + ablations)."""

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs_review"
RESULTS_DIR = REPO_ROOT / "results"
LOG_DIR = RUNS_DIR / "logs"

DOCKER_IMAGE = os.environ.get("MPFAN_DOCKER_IMAGE", "daldidan/mpfan:latest")
DATA_MOUNT = os.environ.get(
    "MPFAN_DATA_MOUNT",
    "/mnt/0578ea01-61ee-40b7-84ae-4a44f210c570/Dongwook/Datasets",
)
DOCKER_SETUP = (
    "cd /mpfan/lamtk && pip install -e . -q && "
    "cd /mpfan && export PYTHONPATH=/mpfan:$PYTHONPATH"
)

DEFAULT_SEEDS = [0, 1, 2, 3, 4]

MODEL_SPECS = {
    "dgcnn": {
        "display": "DGCNN",
        "train_config": "training_dgcnn",
        "test_config": "testing_dgcnn",
        "load_dims": 3,
        "priority": 1,
    },
    "calmnet": {
        "display": "CALM-Net",
        "train_config": "training_mpfan",
        "test_config": "testing_mpfan",
        "load_dims": 6,
        "priority": 2,
        "backbone_type": "ED_DualReID",
    },
    "pointtransformer": {
        "display": "Point Transformer",
        "train_config": "training_pointtransformer",
        "test_config": "testing_pointtransformer",
        "load_dims": 3,
        "priority": 3,
    },
}

ABLATION_SPECS = {
    "mpfan_norm_geo": {
        "display": "PT + DGCNN + CurvEmbed(norm_geo, 7-dim)",
        "train_config": "training_mpfan_norm_geo",
        "test_config": "testing_mpfan_norm_geo",
        "load_dims": 6,
        "backbone_type": "ED_DualReID",
        "curv_embed_mode": "norm_geo",
    },
    "mpfan_posenc": {
        "display": "PT + DGCNN + CurvEmbed(posenc)",
        "train_config": "training_mpfan_posenc",
        "test_config": "testing_mpfan_posenc",
        "load_dims": 6,
        "backbone_type": "ED_DualReID",
        "curv_embed_mode": "posenc",
    },
    "mpfan_dualreid": {
        "display": "PT + DGCNN (no geometric input)",
        "train_config": "training_mpfan_dualreid",
        "test_config": "testing_mpfan_dualreid",
        "load_dims": 3,
        "backbone_type": "DualReID",
    },
}


def docker_cmd(gpu_id, inner_cmd):
    return [
        "docker",
        "run",
        "--rm",
        "--gpus",
        f"device={gpu_id}",
        # DataLoader workers deadlock on the default 64MB /dev/shm during validation
        "--shm-size=8g",
        "--cpus=8",
        "-v",
        f"{REPO_ROOT}:/mpfan",
        "-v",
        f"{DATA_MOUNT}:/mpfan/Datasets",
        DOCKER_IMAGE,
        "bash",
        "-lc",
        inner_cmd,
    ]


def run_logged(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as logf:
        logf.write(f"\n===== {datetime.now().isoformat()} =====\n")
        logf.write(" ".join(cmd) + "\n")
        subprocess.run(cmd, check=True, stdout=logf, stderr=subprocess.STDOUT)


def find_best_checkpoint(run_dir):
    candidates = sorted(run_dir.glob("best_val_match_acc_epoch_*.pth"))
    if not candidates:
        raise FileNotFoundError(f"No best checkpoint found in {run_dir}")
    return candidates[-1]


def container_path(host_path):
    """Map a host path under the repo to its path inside the container mount."""
    return Path(host_path).relative_to(REPO_ROOT).as_posix()


def train_model(spec, run_dir, seed, gpu_id, tag):
    run_dir.mkdir(parents=True, exist_ok=True)
    inner = (
        f"{DOCKER_SETUP} && "
        f"cd /mpfan && CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=localhost "
        f"torchpack dist-run -v -np 1 python tools/train.py "
        f"configs_reid/reid_nuscenes_pts/training/{spec['train_config']}.py "
        f"--seed {seed} --run-dir {container_path(run_dir)} "
        f"--load-dims {spec['load_dims']} --val-subsample-mode fps"
    )
    print(f"[train] {tag} seed={seed} gpu={gpu_id} -> {run_dir}")
    run_logged(docker_cmd(gpu_id, inner), LOG_DIR / f"train_{tag}_seed{seed}.log")


def eval_model(spec, run_dir, seed, gpu_id, tag):
    ckpt = find_best_checkpoint(run_dir)
    ckpt_rel = ckpt.relative_to(RUNS_DIR).with_suffix("").as_posix()
    metrics_path = run_dir / "metrics.json"
    backbone_arg = ""
    if spec.get("backbone_type"):
        backbone_arg = f"--backbone-type {spec['backbone_type']}"
    inner = (
        f"{DOCKER_SETUP} && "
        f"cd /mpfan && CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=localhost "
        f"torchpack dist-run -v -np 1 python tools/eval_checkpoint.py "
        f"--config configs_reid/reid_nuscenes_pts/testing/{spec['test_config']}.py "
        f"--checkpoint {ckpt_rel} --load-dims {spec['load_dims']} "
        f"--val-subsample-mode fps --seed {seed} "
        f"--output {container_path(metrics_path)} --runs-root runs_review {backbone_arg}"
    )
    print(f"[eval] {tag} seed={seed} gpu={gpu_id} ckpt={ckpt.name}")
    run_logged(docker_cmd(gpu_id, inner), LOG_DIR / f"eval_{tag}_seed{seed}.log")
    return json.loads(metrics_path.read_text())


def gpu_worker(jobs, gpu_id, eval_after_train):
    for job in jobs:
        spec = job["spec"]
        run_dir = job["run_dir"]
        seed = job["seed"]
        tag = job["tag"]
        train_model(spec, run_dir, seed, gpu_id, tag)
        if eval_after_train:
            eval_model(spec, run_dir, seed, gpu_id, tag)


def assign_jobs(jobs, gpus):
    groups = {gpu: [] for gpu in gpus}
    for idx, job in enumerate(jobs):
        groups[gpus[idx % len(gpus)]].append(job)
    return groups


def launch_parallel(job_groups, eval_after_train):
    import multiprocessing as mp

    procs = []
    for gpu_id, jobs in job_groups.items():
        if not jobs:
            continue
        p = mp.Process(target=gpu_worker, args=(jobs, gpu_id, eval_after_train))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed with exit code {p.exitcode}")


def build_multiseed_jobs(models, seeds):
    jobs = []
    for model_key in sorted(models, key=lambda m: MODEL_SPECS[m]["priority"]):
        spec = MODEL_SPECS[model_key]
        for seed in seeds:
            jobs.append(
                {
                    "tag": f"multiseed_{model_key}",
                    "spec": spec,
                    "seed": seed,
                    "run_dir": RUNS_DIR / f"multiseed_{model_key}_seed{seed}",
                }
            )
    return jobs


def build_ablation_jobs(model_keys, seed):
    jobs = []
    for model_key in model_keys:
        jobs.append(
            {
                "tag": f"ablation_{model_key}",
                "spec": ABLATION_SPECS[model_key],
                "seed": seed,
                "run_dir": RUNS_DIR / f"ablation_{model_key}_seed{seed}",
            }
        )
    return jobs


def summarize_multiseed(date_suffix, seeds):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for metric_key, metric_label in [
        ("acc_mean", "Accuracy"),
        ("f1_pos", "F1 Positive"),
        ("f1_neg", "F1 Negative"),
    ]:
        table_rows = []
        metric_store = {k: [] for k in MODEL_SPECS}
        for model_key, spec in MODEL_SPECS.items():
            row = {"Model": spec["display"]}
            values = []
            for seed in seeds:
                metrics_path = RUNS_DIR / f"multiseed_{model_key}_seed{seed}" / "metrics.json"
                val = None
                if metrics_path.exists():
                    val = json.loads(metrics_path.read_text()).get(metric_key)
                row[f"Seed{seed}"] = val
                if val is not None:
                    values.append(val)
            if values:
                row["Mean"] = float(np.mean(values))
                row["Std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            table_rows.append(row)
            metric_store[model_key] = values

        csv_path = RESULTS_DIR / f"multiseed_{metric_key}_{date_suffix}.csv"
        if table_rows:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=table_rows[0].keys())
                writer.writeheader()
                writer.writerows(table_rows)

    md_lines = [
        f"# Multi-seed Training Variability ({date_suffix})",
        "",
        "This experiment measures training/optimization uncertainty (run-to-run variability), "
        "not test-set sampling uncertainty.",
        "",
    ]
    for metric_key, metric_label in [
        ("acc_mean", "Accuracy"),
        ("f1_pos", "F1 Positive"),
        ("f1_neg", "F1 Negative"),
    ]:
        md_lines.append(f"## {metric_label}")
        md_lines.append("")
        rows = []
        metric_store = {}
        for model_key, spec in MODEL_SPECS.items():
            row = {"Model": spec["display"]}
            values = []
            for seed in seeds:
                metrics_path = RUNS_DIR / f"multiseed_{model_key}_seed{seed}" / "metrics.json"
                val = None
                if metrics_path.exists():
                    val = json.loads(metrics_path.read_text()).get(metric_key)
                row[f"Seed{seed}"] = val
                if val is not None:
                    values.append(val)
            if values:
                row["Mean"] = float(np.mean(values))
                row["Std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            rows.append(row)
            metric_store[model_key] = values
        md_lines.append(_markdown_table(rows))
        md_lines.append("")

    md_lines.append("## Statistical Tests")
    md_lines.append("")
    for metric_key, metric_label in [("acc_mean", "Acc"), ("f1_pos", "F1_pos"), ("f1_neg", "F1_neg")]:
        calm_vals = [
            json.loads((RUNS_DIR / f"multiseed_calmnet_seed{s}" / "metrics.json").read_text())[metric_key]
            for s in seeds
            if (RUNS_DIR / f"multiseed_calmnet_seed{s}" / "metrics.json").exists()
        ]
        for baseline_key, label in [
            ("dgcnn", "CALM-Net vs DGCNN"),
            ("pointtransformer", "CALM-Net vs Point Transformer"),
        ]:
            base_vals = [
                json.loads((RUNS_DIR / f"multiseed_{baseline_key}_seed{s}" / "metrics.json").read_text())[metric_key]
                for s in seeds
                if (RUNS_DIR / f"multiseed_{baseline_key}_seed{s}" / "metrics.json").exists()
            ]
            if len(calm_vals) >= 2 and len(calm_vals) == len(base_vals):
                t_stat, t_p = stats.ttest_rel(np.array(calm_vals), np.array(base_vals))
                try:
                    _, w_p = stats.wilcoxon(calm_vals, base_vals)
                except ValueError:
                    w_p = float("nan")
                md_lines.append(
                    f"- **{label} ({metric_label})**: paired t-test p={t_p:.4g}, Wilcoxon p={w_p:.4g}"
                )
    md_path = RESULTS_DIR / f"multiseed_summary_{date_suffix}.md"
    md_path.write_text("\n".join(md_lines) + "\n")
    print(f"Wrote {md_path}")


def summarize_ablation(date_suffix, seed):
    rows = []
    for model_key, spec in ABLATION_SPECS.items():
        metrics_path = RUNS_DIR / f"ablation_{model_key}_seed{seed}" / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        rows.append(
            {
                "Experiment": spec["display"],
                "Acc": metrics.get("acc_mean"),
                "F1_pos": metrics.get("f1_pos"),
                "F1_neg": metrics.get("f1_neg"),
            }
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"ablation_norm_geo_{date_suffix}.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    posenc_path = RESULTS_DIR / f"ablation_posenc_vs_curv_{date_suffix}.md"
    posenc_lines = [
        f"# Ablation: Positional Encoding vs Curvature ({date_suffix})",
        "",
        _markdown_table(rows) if rows else "_No completed ablation runs yet._",
        "",
        "## Interpretation",
        "",
        "_To be filled in by the authors._",
        "",
    ]
    posenc_path.write_text("\n".join(posenc_lines))
    print(f"Wrote {csv_path} and {posenc_path}")


def _markdown_table(rows):
    if not rows:
        return "_No rows._"
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        cells = []
        for h in headers:
            val = row.get(h)
            if val is None:
                cells.append("—")
            elif isinstance(val, float):
                cells.append(f"{val:.6f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["multiseed", "ablation", "summarize", "all"], required=True)
    parser.add_argument("--models", default="dgcnn,calmnet,pointtransformer")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--ablation-models", default="mpfan_norm_geo,mpfan_posenc,mpfan_dualreid")
    parser.add_argument("--ablation-seed", type=int, default=0)
    parser.add_argument("--date-suffix", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    if args.task == "summarize":
        summarize_multiseed(args.date_suffix, seeds)
        summarize_ablation(args.date_suffix, args.ablation_seed)
        return

    if args.task in ("multiseed", "all"):
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        jobs = build_multiseed_jobs(models, seeds)
        groups = assign_jobs(jobs, gpus)
        print(f"Launching {len(jobs)} multi-seed jobs on GPUs {gpus}")
        launch_parallel(groups, eval_after_train=not args.skip_eval)

    if args.task in ("ablation", "all"):
        models = [m.strip() for m in args.ablation_models.split(",") if m.strip()]
        jobs = build_ablation_jobs(models, args.ablation_seed)
        groups = assign_jobs(jobs, gpus)
        print(f"Launching {len(jobs)} ablation jobs on GPUs {gpus}")
        launch_parallel(groups, eval_after_train=not args.skip_eval)

    if args.task == "all":
        summarize_multiseed(args.date_suffix, seeds)
        summarize_ablation(args.date_suffix, args.ablation_seed)


if __name__ == "__main__":
    main()
