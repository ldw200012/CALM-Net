"""GPU pinning and logging helpers.

Project rule: every training / inference / simulation entry point must use
physical GPU 3 only. ``pin_gpu3()`` must be called before ``torch`` is imported
anywhere in the process; inside the process that GPU is visible as ``cuda:0``,
so code must never say ``cuda:3``.
"""

from __future__ import annotations

import datetime as _dt
import os
import subprocess
from pathlib import Path

TARGET_GPU = "3"
DEVICE = "cuda:0"  # physical GPU 3 seen through CUDA_VISIBLE_DEVICES


def pin_gpu3() -> None:
    """Restrict the process to physical GPU 3. Call before importing torch."""
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    if previous not in (None, "", TARGET_GPU):
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES is already set to {previous!r}; this project "
            f"requires GPU {TARGET_GPU} only."
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = TARGET_GPU


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:  # nvidia-smi absent or wedged
        return f"<failed: {exc}>"


def _torch_report() -> str:
    """Equivalent of the mandated `torch.cuda.current_device()` start-up check."""
    code = (
        "import torch;"
        "print('torch', torch.__version__, 'available', torch.cuda.is_available(),"
        " 'visible_count', torch.cuda.device_count());"
        "print('current_device', torch.cuda.current_device(),"
        " torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=TARGET_GPU)
    try:
        proc = subprocess.run(
            ["python", "-c", code], capture_output=True, text=True, timeout=300, env=env
        )
        return (proc.stdout + proc.stderr).strip()
    except Exception as exc:
        return f"<failed: {exc}>"


def log_gpu_state(log_path: Path, tag: str, torch_check: bool = False) -> None:
    """Append a timestamped GPU-3 memory snapshot to ``log_path``."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"=== {tag} @ {_dt.datetime.now().isoformat(timespec='seconds')} ===",
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} "
        f"(target physical GPU {TARGET_GPU}, addressed in code as {DEVICE})",
        "nvidia-smi (all GPUs, uuid+memory):",
        _run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
                "--format=csv",
            ]
        ),
        f"nvidia-smi processes on GPU {TARGET_GPU}:",
        _run(
            [
                "nvidia-smi",
                "-i",
                TARGET_GPU,
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv",
            ]
        ),
    ]
    if torch_check:
        lines += ["torch device check (must report exactly 1 visible device):", _torch_report()]
    with log_path.open("a") as fh:
        fh.write("\n".join(lines) + "\n\n")
