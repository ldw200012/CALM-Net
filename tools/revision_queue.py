#!/usr/bin/env python3
"""Minimal per-GPU job queue for the revision training runs (run inside docker).

  python tools/revision_queue.py add  --name abl_ptdg --config configs_reid/.../training_x.py --seed 66 [--load-dims 6]
  python tools/revision_queue.py worker --gpu 0        # claims pending jobs one at a time until none are left
  python tools/revision_queue.py status

Each job trains with tools/train.py (torchpack, 1 process) and then evaluates the
best-validation checkpoint with tools/eval_reid_predictions.py.
"""
import argparse, datetime, fcntl, json, os, subprocess, sys, time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
QDIR = REPO_ROOT / "revision" / "queue"
JOBS = QDIR / "jobs.json"
LOCK = QDIR / "jobs.lock"


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class locked:
    def __enter__(self):
        QDIR.mkdir(parents=True, exist_ok=True)
        self.fh = open(LOCK, "w")
        fcntl.flock(self.fh, fcntl.LOCK_EX)
        self.jobs = json.load(open(JOBS)) if JOBS.exists() else []
        return self

    def save(self):
        tmp = JOBS.with_suffix(".tmp")
        json.dump(self.jobs, open(tmp, "w"), indent=1)
        os.replace(tmp, JOBS)

    def __exit__(self, *a):
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def cmd_add(a):
    with locked() as L:
        if any(j["name"] == a.name for j in L.jobs):
            print(f"[add] {a.name} already queued"); return
        L.jobs.append(dict(name=a.name, config=a.config, seed=a.seed, load_dims=a.load_dims,
                           run_dir=a.run_dir or f"revision/runs/rev3_{a.name}", status="pending",
                           priority=a.priority, added=now()))
        L.jobs.sort(key=lambda j: j.get("priority", 100))
        L.save()
        print(f"[add] {a.name}")


def claim(gpu):
    with locked() as L:
        for j in L.jobs:
            if j["status"] == "pending":
                j.update(status="running", gpu=gpu, started=now(), pid=os.getpid())
                L.save()
                return dict(j)
    return None


def finish(name, status, **kw):
    with locked() as L:
        for j in L.jobs:
            if j["name"] == name:
                j.update(status=status, finished=now(), **kw)
        L.save()


def run_job(j, gpu):
    run_dir = REPO_ROOT / j["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MASTER_ADDR="localhost", PYTHONUNBUFFERED="1")
    log = open(run_dir / "queue_train.log", "a")
    train = ["torchpack", "dist-run", "-v", "-np", "1", "python", "tools/train.py", j["config"],
             "--seed", str(j["seed"]), "--run-dir", j["run_dir"], "--load-dims", str(j["load_dims"]),
             "--val-subsample-mode", "fps"]
    log.write(f"\n=== {now()} GPU{gpu} :: {' '.join(train)}\n"); log.flush()
    rc = subprocess.call(train, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        return "failed_train", rc
    ev_env = dict(env, ANALYSIS_GPU=str(gpu)); ev_env.pop("CUDA_VISIBLE_DEVICES", None)
    ev = ["python", "tools/eval_reid_predictions.py", "--run-dir", j["run_dir"], "--tag", j["name"], "--force"]
    log.write(f"\n=== {now()} eval :: {' '.join(ev)}\n"); log.flush()
    rc = subprocess.call(ev, cwd=REPO_ROOT, env=ev_env, stdout=log, stderr=subprocess.STDOUT)
    return ("done" if rc == 0 else "failed_eval"), rc


def cmd_worker(a):
    while True:
        j = claim(a.gpu)
        if j is None:
            print(f"[worker gpu{a.gpu}] no pending jobs, exiting"); return
        print(f"[worker gpu{a.gpu}] {now()} start {j['name']}", flush=True)
        try:
            status, rc = run_job(j, a.gpu)
        except Exception as e:  # noqa
            status, rc = "failed_exception", str(e)
        finish(j["name"], status, rc=rc)
        print(f"[worker gpu{a.gpu}] {now()} {j['name']} -> {status} ({rc})", flush=True)
        if a.once:
            return


def cmd_set(a):
    """Change the status of the named jobs (e.g. pending <-> hold)."""
    with locked() as L:
        for j in L.jobs:
            if j["name"] in a.names and j["status"] in a.from_status:
                j["status"] = a.status; print(f"[set] {j['name']} -> {a.status}")
        L.save()


def cmd_status(a):
    jobs = json.load(open(JOBS)) if JOBS.exists() else []
    for j in jobs:
        print(f"{j['status']:>16} gpu={j.get('gpu','-'):<3} {j['name']:<28} seed={j['seed']} {j.get('started','')} {j.get('finished','')}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("add"); s.add_argument("--name", required=True); s.add_argument("--config", required=True)
    s.add_argument("--seed", type=int, default=66); s.add_argument("--load-dims", type=int, default=6)
    s.add_argument("--run-dir", default=None); s.add_argument("--priority", type=int, default=100); s.set_defaults(f=cmd_add)
    s = sp.add_parser("worker"); s.add_argument("--gpu", type=int, required=True); s.add_argument("--once", action="store_true"); s.set_defaults(f=cmd_worker)
    s = sp.add_parser("status"); s.set_defaults(f=cmd_status)
    s = sp.add_parser("set"); s.add_argument("--names", nargs="+", required=True); s.add_argument("--status", required=True)
    s.add_argument("--from-status", nargs="+", default=["pending", "hold"]); s.set_defaults(f=cmd_set)
    a = p.parse_args(); a.f(a)
