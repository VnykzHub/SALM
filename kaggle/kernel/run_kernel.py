"""Kaggle kernel entry point for SALM (adapted from KaggleOPS/run_kernel.py).

Layout on Kaggle:
  /kaggle/input/.../salm-code/   flattened .py files (salm--model.py -> salm/model.py)
  /kaggle/input/.../salm-data/   train.jsonl, test_in.jsonl, ood.jsonl, signals.pkl
  /kaggle/input/.../<prev>/      runs/<RUN>/...              [optional: a previous session's
                                 output (kernel_resume/ attaches salm-training's output)]
  /kaggle/working/               SALM/ (code), runs/, logs/  [writable, notebook output]

The model is 42M params, so DDP buys nothing: the two T4s run two independent run
queues in parallel (one process per GPU, CUDA_VISIBLE_DEVICES pinned).
  GPU 0: B (signals + CoT teacher) -> C (latent K=6) -> D (latent K=10), then eval
  GPU 1: A (bytes-only) -> E ablations (each signal dropped, from scratch), then eval
Every phase checkpoints each epoch and a rerun resumes, so if the session dies,
attach this kernel's output as the ckpt dataset and run again.

No internet is needed: signals are precomputed locally and shipped in salm-data.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORKING = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
REPO = WORKING / "SALM"
RUNS = WORKING / "runs"
LOGS = WORKING / "logs"

PRESET = os.environ.get("SALM_PRESET", "full")
EPOCHS = os.environ.get("SALM_EPOCHS", "10")
TECHS = ["regex", "bow", "tfidf", "bm25", "word2vec", "fasttext", "gliner", "position"]

QUEUES = {
    0: [("train", "B", []), ("train", "C", ["--teacher", "runs/B/phase1.pt"]),
        ("train", "D", ["--teacher", "runs/B/phase1.pt"]),
        ("eval", "B", ["phase1"]), ("eval", "C", ["phase2"]), ("eval", "D", ["phase2"])],
    1: [("train", "A", []), ("eval", "A", ["phase1"])]
       + [("train", f"E:{t}", []) for t in TECHS]
       + [("eval", f"E:{t}", ["phase2"]) for t in TECHS],
}


def find_mount(*required: str) -> Path | None:
    for d in [INPUT] + sorted(p for p in INPUT.rglob("*") if p.is_dir()):
        if all((d / r).exists() for r in required):
            return d
    return None


def stage_code() -> None:
    src = find_mount("salm--model.py", "salm--train.py")
    if src is None:
        sys.exit("salm-code dataset not attached (no salm--model.py under /kaggle/input)")
    for f in sorted(src.glob("*.py")):
        rel = Path(*f.stem.split("--")).with_suffix(".py")
        (REPO / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, REPO / rel)
    for pkg in [REPO / "salm", REPO / "salm" / "data"]:
        (pkg / "__init__.py").touch(exist_ok=True)
    print(f"code: {src} -> {REPO}", flush=True)


def stage_data() -> Path:
    src = find_mount("train.jsonl", "ood.jsonl", "signals.pkl")
    if src is None:
        sys.exit("salm-data dataset not attached (train.jsonl, ood.jsonl, signals.pkl)")
    dst = REPO / "data"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    print(f"data: {src} -> {dst}", flush=True)
    return dst


def stage_checkpoints() -> None:
    """Copy runs/ from a read-only ckpt mount so training can resume and overwrite."""
    src = find_mount("runs")
    if src is None:
        print("no checkpoint mount, fresh run", flush=True)
        return
    for f in (src / "runs").rglob("*"):
        if f.is_file() and f.suffix in (".pt", ".json"):
            out = RUNS / f.relative_to(src / "runs")
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out)
    print(f"resuming from checkpoints in {src}", flush=True)


def run_dir(run):
    return f"runs/{run.replace(':', '_')}"


def build_cmd(kind, run, extra):
    py = [sys.executable, "-m"]
    if kind == "train":
        return py + ["salm.train", "--run", run, "--data", "data", "--out", run_dir(run),
                     "--preset", PRESET, "--epochs", EPOCHS] + extra
    ckpt = f"{run_dir(run)}/{extra[0]}.pt"
    return py + ["salm.evaluate", "--ckpt", ckpt, "--mode", extra[0], "--data", "data", "--audit"]


def queue_script(gpu):
    """One shell script per GPU so the queue keeps going if a single step fails.
    Finished evals are skipped (their json exists); finished training phases are skipped
    by salm.train itself, so a resumed session only does what is left."""
    lines = ["set -u", f"cd {REPO}"]
    for kind, run, extra in QUEUES[gpu]:
        cmd = " ".join(f"'{c}'" for c in build_cmd(kind, run, extra))
        log = LOGS / f"gpu{gpu}_{kind}_{run.replace(':', '_')}.log"
        step = f"echo '>>> {kind} {run}'; {cmd} > {log} 2>&1 || echo 'FAILED {kind} {run}'"
        if kind == "eval":
            done = f"{run_dir(run)}/{extra[0]}.eval_{extra[0]}.json"
            step = f"if [ -f '{done}' ]; then echo 'skip eval {run} (done)'; else {step}; fi"
        lines.append(step)
    return "\n".join(lines)


def last_line(path):
    try:
        lines = [l for l in path.read_text(errors="replace").splitlines() if l.strip()]
        return lines[-1][-140:] if lines else ""
    except OSError:
        return ""


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    stage_code()
    stage_data()
    stage_checkpoints()
    (REPO / "runs").unlink(missing_ok=True) if (REPO / "runs").is_symlink() else None
    if not (REPO / "runs").exists():
        (REPO / "runs").symlink_to(RUNS)  # outputs land in /kaggle/working/runs

    import torch
    n_gpu = torch.cuda.device_count()
    print(f"visible GPUs: {n_gpu}", flush=True)
    if n_gpu == 0:
        sys.exit("no GPU visible: set the notebook accelerator to GPU T4 x2")
    gpus = [0, 1] if n_gpu > 1 else [0]
    if n_gpu == 1:  # single GPU: run both queues back to back
        QUEUES[0] = QUEUES[0] + QUEUES[1]

    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=str(REPO))
    procs = []
    for g in gpus:
        script = LOGS / f"queue_gpu{g}.sh"
        script.write_text(queue_script(g))
        procs.append(subprocess.Popen(["bash", str(script)], env=dict(env, CUDA_VISIBLE_DEVICES=str(g)),
                                      stdout=open(LOGS / f"queue_gpu{g}.log", "w"), stderr=subprocess.STDOUT))
        print(f"GPU {g}: {len(QUEUES[g])} steps, log {LOGS}/queue_gpu{g}.log", flush=True)
    t0 = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(60)
        parts = []
        for g in gpus:
            step = last_line(LOGS / f"queue_gpu{g}.log") or "starting"
            logs = sorted(LOGS.glob(f"gpu{g}_*.log"), key=lambda p: p.stat().st_mtime)
            parts.append(f"{step} :: {last_line(logs[-1]) if logs else ''}")
        print(f"[{(time.time() - t0) / 60:.0f} min] " + " | ".join(parts), flush=True)
    subprocess.call([sys.executable, "-m", "salm.summarize", "--runs", str(RUNS)], cwd=str(REPO), env=env)


if __name__ == "__main__":
    main()
