"""Two-phase training.

Phase 1 (teacher / explicit CoT):  next-byte loss on assistant bytes, reasoning included.
Phase 2 (latent): reasoning replaced by K pause tokens; next-byte loss on the answer bytes
                  + lam * MSE(h at pause k of segment s, teacher mean hidden of sentence
                  chunk k of segment s). Student is initialised from the phase-1 weights.

Fixes vs the doc:
  * Teacher cache was one mean per REASON..ANS segment, but phase 2 aligned pause j to
    cache row j, so pause 2 of turn 1 was matched to turn 2's mean. Now the teacher stores
    [segment][chunk] means (sentences grouped into <= K chunks) and pause k of segment s
    aligns to chunk k of segment s. Pauses without a chunk are masked, not zero-padded.
  * Loss only on assistant tokens (the doc also trained on predicting user text,
    including the colleague's tempting wrong answer).
  * Fixed K pauses per reasoning segment, so inference uses the same budget as training
    (the model cannot see per-row sentence counts at test time).
  * Teacher cache is indexed by row id, not by batch offset.

    python -m salm.train --run C --data data --out runs/C --preset full
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import SALM, SALMConfig, collate, lm_loss
from .signals import TECHNIQUES, load_signal_cache
from .tokens import encode

PRESETS = {
    "full": dict(d=512, n_tok_layers=8, n_sig_layers=2, n_heads=8),
    "small": dict(d=256, n_tok_layers=4, n_sig_layers=2, n_heads=4),
    "tiny": dict(d=64, n_tok_layers=2, n_sig_layers=1, n_heads=4, max_len=768, dropout=0.0),
}

RUNS = {
    # run: (techniques, phases, n_pause)
    "A": ([], [1], 6),                  # bytes-only CoT baseline
    "B": (TECHNIQUES, [1], 6),          # signals + CoT (also the teacher for C/D)
    "C": (TECHNIQUES, [1, 2], 6),       # signals + latent
    "D": (TECHNIQUES, [1, 2], 10),      # pause budget 10
}


def amp_ctx(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return torch.autocast("cpu", enabled=False)


def batches(rows, bs, shuffle, seed=0):
    idx = list(range(len(rows)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [rows[j] for j in idx[i:i + bs]]


def text_lens(batch):
    return [len(r["puzzle"]) for r in batch]


def phase1_step(model, batch, sig_cache, opt, scaler, cfg_n_pause):
    enc = [encode(r, "phase1", cfg_n_pause) for r in batch]
    ids, tmask = collate(enc, model.cfg.max_len, model.device)
    with amp_ctx(model.device):
        out = model(ids, [sig_cache[r["id"]] for r in batch], text_lens(batch))
        loss = lm_loss(out["logits"], ids, tmask)
    _backward(model, loss, opt, scaler)
    return {"lm": loss.item()}


@torch.no_grad()
def cache_teacher_hidden(teacher, rows, sig_cache, n_pause, bs=16):
    """{row_id: [per reasoning segment: FloatTensor [n_chunks<=K, d]]} from the phase-1 model."""
    teacher.eval()
    cache = {}
    for batch in batches(rows, bs, shuffle=False):
        enc = [encode(r, "phase1", n_pause) for r in batch]
        ids, _ = collate(enc, teacher.cfg.max_len, teacher.device)
        with amp_ctx(teacher.device):
            h = teacher(ids, [sig_cache[r["id"]] for r in batch], text_lens(batch))["h"].float()
        for j, r in enumerate(batch):
            segs = []
            for chunks in enc[j][2]["reason_chunks"]:
                means = [h[j, a:b].mean(0) for a, b in chunks if b <= h.size(1)]
                segs.append(torch.stack(means).cpu() if means else torch.zeros(0, h.size(-1)))
            cache[r["id"]] = segs
    return cache


def phase2_step(model, batch, sig_cache, teacher_cache, opt, scaler, n_pause, lam=0.5):
    enc = [encode(r, "phase2", n_pause) for r in batch]
    ids, tmask = collate(enc, model.cfg.max_len, model.device)
    with amp_ctx(model.device):
        out = model(ids, [sig_cache[r["id"]] for r in batch], text_lens(batch))
        loss_lm = lm_loss(out["logits"], ids, tmask)
    h = out["h"].float()
    bi, pi, tgt = [], [], []
    for j, r in enumerate(batch):
        for seg_pos, th in zip(enc[j][2]["pause_pos"], teacher_cache[r["id"]]):
            for k in range(min(len(seg_pos), th.size(0))):
                if seg_pos[k] < h.size(1):
                    bi.append(j); pi.append(seg_pos[k]); tgt.append(th[k])
    if tgt:
        loss_align = F.mse_loss(h[bi, pi], torch.stack(tgt).to(h.device))
    else:
        loss_align = h.sum() * 0.0
    loss = loss_lm + lam * loss_align
    _backward(model, loss, opt, scaler)
    return {"lm": loss_lm.item(), "align": loss_align.item()}


def _backward(model, loss, opt, scaler):
    opt.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def make_opt(model, lr, total_steps, warmup=100):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    return opt, sched


def train_phase(model, rows, sig_cache, phase, epochs, bs, lr, n_pause, out_dir=None,
                teacher_cache=None, lam=0.5, log_every=20, max_steps=None):
    """Train one phase. With out_dir, checkpoints after every epoch (weights, optimizer,
    scheduler, scaler) and resumes from phase{N}.pt if it exists, skipping the phase
    entirely if that checkpoint is marked done. Kaggle sessions die; this makes a rerun
    of the same command pick up where it stopped."""
    steps = epochs * math.ceil(len(rows) / bs)
    if max_steps:
        steps = min(steps, max_steps)
    opt, sched = make_opt(model, lr, steps, warmup=min(100, max(1, steps // 10)))
    scaler = torch.amp.GradScaler("cuda") if model.device.type == "cuda" else None
    hist, step, t0, start_ep = [], 0, time.time(), 0
    ck_path = Path(out_dir) / f"phase{phase}.pt" if out_dir is not None else None
    if ck_path is not None and ck_path.exists():
        ck = torch.load(ck_path, map_location=model.device)
        model.load_state_dict(ck["state"])
        if ck.get("done"):
            print(f"[phase{phase}] {ck_path} is complete, skipping", flush=True)
            return hist
        if "opt" in ck:
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            if scaler is not None and ck.get("scaler"):
                scaler.load_state_dict(ck["scaler"])
        start_ep, step = ck["epoch"] + 1, ck.get("step", 0)
        print(f"[phase{phase}] resuming from {ck_path} at epoch {start_ep}", flush=True)
    for ep in range(start_ep, epochs):
        model.train()
        for batch in batches(rows, bs, shuffle=True, seed=ep):
            if phase == 1:
                m = phase1_step(model, batch, sig_cache, opt, scaler, n_pause)
            else:
                m = phase2_step(model, batch, sig_cache, teacher_cache, opt, scaler, n_pause, lam)
            sched.step()
            step += 1
            m.update(step=step, epoch=ep)
            hist.append(m)
            if step % log_every == 0:
                print(f"[phase{phase}] ep {ep} step {step}/{steps} " +
                      " ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, float)) +
                      f" ({time.time() - t0:.0f}s)", flush=True)
            if max_steps and step >= max_steps:
                break
        finished = ep == epochs - 1 or bool(max_steps and step >= max_steps)
        if ck_path is not None:
            extra = {"epoch": ep, "step": step, "n_pause": n_pause, "done": finished}
            if not finished:  # optimizer state only while resumable; keeps outputs ~3x smaller
                extra.update(opt=opt.state_dict(), sched=sched.state_dict(),
                             scaler=scaler.state_dict() if scaler is not None else None)
            save_ckpt(model, ck_path, extra=extra)
        if finished:
            break
    return hist


def save_ckpt(model, path, extra=None):
    """Atomic save (tmp file then os.replace) so a killed session never leaves a torn file."""
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"cfg": model.cfg.to_dict(), "state": model.state_dict(), **(extra or {})}, tmp)
    os.replace(tmp, path)


def load_ckpt(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    model = SALM(SALMConfig(**ck["cfg"])).to(device)
    model.load_state_dict(ck["state"])
    return model, ck


def main():
    from .data.build import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="C", help="A|B|C|D|E:<technique>")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preset", default="full", choices=PRESETS)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--teacher", default=None, help="phase-1 checkpoint to reuse (e.g. runs/B/phase1.pt)")
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args()

    if a.run.startswith("E:"):  # ablation: C minus one technique
        drop = a.run[2:]
        techs, phases, n_pause = [t for t in TECHNIQUES if t != drop], [1, 2], 6
    else:
        techs, phases, n_pause = RUNS[a.run]
    out = Path(a.out or f"runs/{a.run.replace(':', '_')}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load(Path(a.data))
    sig_cache = load_signal_cache(Path(a.data) / "signals.pkl")
    n_fam = len(next(iter(sig_cache.values()))["bow"]["proba"])  # train families in this dataset
    cfg = SALMConfig(**PRESETS[a.preset], techniques=list(techs), n_fam=n_fam)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"run": a.run, "cfg": cfg.to_dict(), "args": vars(a)}, open(out / "config.json", "w"), indent=1)

    if a.teacher:
        model, _ = load_ckpt(a.teacher, device)
        model.cfg.techniques = list(techs)
    else:
        model = SALM(cfg).to(device)
    print(f"run {a.run}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, techniques={techs}")
    if 1 in phases and not a.teacher:
        train_phase(model, data["train"], sig_cache, 1, a.epochs, a.bs, a.lr, n_pause, out, max_steps=a.max_steps)
    if 2 in phases:
        tpath = out / "teacher_hidden.pt"
        if tpath.exists():
            tcache = torch.load(tpath)
        else:
            if (out / "phase2.pt").exists():
                raise RuntimeError(f"{out}/phase2.pt exists but teacher_hidden.pt is missing")
            teacher = copy.deepcopy(model)
            tcache = cache_teacher_hidden(teacher, data["train"], sig_cache, n_pause)
            torch.save(tcache, tpath)
            del teacher
        train_phase(model, data["train"], sig_cache, 2, a.epochs, a.bs, a.lr, n_pause, out,
                    teacher_cache=tcache, lam=a.lam, max_steps=a.max_steps)


if __name__ == "__main__":
    main()
