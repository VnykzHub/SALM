"""Greedy decoding, exact-match eval, and the cross-attention audit (H5).

Fixes vs the doc:
  * `final_answer in pred_text` alone counts "$0.05" as a hit inside "$0.055" or when the
    model lists several answers. We report strict exact match on the text after ANS
    ("The answer is: X.") and the doc's substring metric side by side.
  * Phase-2 decoding forces REASON + K pauses + ANS, exactly as in training.
  * mean output length counts pause positions too, so H4 compares like with like.
  * The audit reports both total attention mass per technique and mass per token
    (techniques with many tokens, like regex spans, otherwise win by count).

    python -m salm.evaluate --ckpt runs/C/phase2.pt --mode phase2 --data data
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch

from .model import CLS_TECH
from .signals import TECHNIQUES, load_signal_cache
from .tokens import ANS, END, N_BYTES, REASON, decode, pause_id, prompt_ids

_ANS_RE = re.compile(r"The answer is:\s*(.+?)\.?\s*$", re.S)


@torch.no_grad()
def generate_batch(model, rows, sigs, mode="phase2", n_pause=6, max_new=400, sample=False, temp=1.0, gen=None,
                   cached=True):
    """Batched greedy/sampled decoding with a KV cache (prompt encoded once, then one
    token per step). Rows are left-padded; each keeps its own positions. Stops as soon as
    every row has emitted END. Returns [generated ids after ASST] per row.
    cached=False uses the original full-recompute path (kept for testing)."""
    from .model import decode_prefill, decode_step
    model.eval()
    forced = [REASON] + ([pause_id(k) for k in range(n_pause)] + [ANS] if mode == "phase2" else [])
    prompts = [prompt_ids(r) + forced for r in rows]
    tl = [len(r["puzzle"]) for r in rows]
    if not cached:
        return _generate_uncached(model, rows, sigs, prompts, tl, len(forced), max_new, sample, temp, gen)
    budget = model.cfg.max_len - 1
    prompts = [p[-(budget - max_new):] if len(p) > budget - max_new else p for p in prompts]
    L = max(len(p) for p in prompts)
    ids = torch.zeros(len(rows), L, dtype=torch.long, device=model.device)
    real = torch.zeros(len(rows), L, dtype=torch.bool, device=model.device)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p, device=model.device)
        real[i, L - len(p):] = True
    logits, state = decode_prefill(model, ids, real, sigs, tl)
    outs = [list(forced) for _ in rows]
    done = torch.zeros(len(rows), dtype=torch.bool, device=model.device)
    for _ in range(max_new):
        logits = logits.float()
        if sample:
            nxt = torch.multinomial((logits / temp).softmax(-1).cpu(), 1, generator=gen).squeeze(1).to(model.device)
        else:
            nxt = logits.argmax(-1)
        for i in range(len(rows)):
            if not done[i]:
                outs[i].append(int(nxt[i]))
        done |= nxt == END
        if bool(done.all()):
            break
        logits, state = decode_step(model, nxt, state)
    return outs


def _generate_uncached(model, rows, sigs, prompts, tl, n_forced, max_new, sample, temp, gen):
    seqs = [list(p) for p in prompts]
    starts = [len(p) - n_forced for p in prompts]
    done = [False] * len(rows)
    for _ in range(max_new):
        if all(done):
            break
        L = min(max(len(s) for s in seqs), model.cfg.max_len)
        x = torch.zeros(len(rows), L, dtype=torch.long, device=model.device)
        last = []
        for i, s in enumerate(seqs):
            s = s[-L:]
            x[i, : len(s)] = torch.tensor(s, device=model.device)
            last.append(len(s) - 1)
        logits = model(x, sigs, tl)["logits"].float()
        logits = logits[torch.arange(len(rows), device=model.device), torch.tensor(last, device=model.device)]
        if sample:
            nxt = torch.multinomial((logits / temp).softmax(-1).cpu(), 1, generator=gen).squeeze(1).tolist()
        else:
            nxt = logits.argmax(-1).tolist()
        for i, t in enumerate(nxt):
            if not done[i]:
                seqs[i].append(int(t))
                done[i] = t == END
    return [s[st:] for s, st in zip(seqs, starts)]


def generate(model, row, sig, mode="phase2", n_pause=6, max_new=400, sample=False, temp=1.0, gen=None):
    """Single row. Returns (generated ids after ASST, decoded answer text after ANS)."""
    new = generate_batch(model, [row], [sig], mode, n_pause, max_new, sample, temp, gen)[0]
    return new, answer_text(new)


def answer_text(new_ids):
    if ANS not in new_ids:
        return ""
    after = new_ids[new_ids.index(ANS) + 1:]
    if END in after:
        after = after[: after.index(END)]
    return bytes(t for t in after if 6 <= t < N_BYTES).decode("utf-8", errors="ignore")


def reasoning_text(new_ids):
    if REASON not in new_ids:
        return ""
    body = new_ids[new_ids.index(REASON) + 1:]
    if ANS in body:
        body = body[: body.index(ANS)]
    return bytes(t for t in body if 6 <= t < N_BYTES).decode("utf-8", errors="ignore")


def extract_answer(ans_text):
    m = _ANS_RE.search(ans_text.strip())
    return m.group(1).strip() if m else ans_text.strip()


def evaluate(model, rows, sig_cache, mode="phase2", n_pause=6, max_new=400, show=0, bs=32):
    exact = sub = 0
    per_family = defaultdict(lambda: [0, 0, 0])
    lens, samples = [], []
    outs = []
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        outs += generate_batch(model, chunk, [sig_cache[r["id"]] for r in chunk], mode, n_pause, max_new)
    for r, new in zip(rows, outs):
        ans = answer_text(new)
        gt = r["final_answer"]
        e, s = extract_answer(ans) == gt, gt in decode(new)
        exact += e; sub += s
        pf = per_family[r["family"]]
        pf[0] += e; pf[1] += s; pf[2] += 1
        lens.append(len(new))
        if len(samples) < show:
            samples.append({"id": r["id"], "gt": gt, "pred": decode(new)})
    n = max(len(rows), 1)
    return {"n": len(rows), "exact_match": exact / n, "substring_match": sub / n,
            "per_family": {f: {"exact": a / t, "substring": b / t, "n": t} for f, (a, b, t) in per_family.items()},
            "mean_output_tokens": sum(lens) / n, "samples": samples}


@torch.no_grad()
def attention_audit(model, rows, sig_cache, mode="phase2", n_pause=6):
    """Mean cross-attention from the answer-turn tokens to each signal technique,
    averaged over decoder layers and rows (teacher-forced on the gold sequence)."""
    from .model import collate
    from .tokens import encode
    model.eval()
    names = TECHNIQUES + ["[SIG]"]
    mass, per_tok, cnt = defaultdict(float), defaultdict(float), 0
    for r in rows:
        enc = [encode(r, mode, n_pause, max_turns=2)]
        ids, tmask = collate(enc, model.cfg.max_len, model.device)
        out = model(ids, [sig_cache[r["id"]]], [len(r["puzzle"])], need_weights=True)
        w = torch.stack(out["cross_attn"]).mean(0)[0]  # [T, K]
        w = w[tmask[0]]                                 # assistant positions only
        techs = torch.tensor(out["sig_techs"][0])
        for tid in techs.unique().tolist():
            sel = techs == tid
            nm = names[tid] if tid != CLS_TECH else "[SIG]"
            mass[nm] += w[:, sel].sum(-1).mean().item()
            per_tok[nm] += w[:, sel].mean().item()
        cnt += 1
    return {"mass": {k: v / cnt for k, v in mass.items()}, "per_token": {k: v / cnt for k, v in per_tok.items()}}


def main():
    from .data.build import load
    from .train import load_ckpt
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", default="phase2", choices=["phase1", "phase2"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--splits", default="test_in,ood")
    ap.add_argument("--n-pause", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_ckpt(a.ckpt, device)
    n_pause = a.n_pause or ck.get("n_pause", 6)
    data = load(Path(a.data))
    sig = load_signal_cache(Path(a.data) / "signals.pkl")
    res = {}
    for sp in a.splits.split(","):
        rows = data[sp][: a.limit]
        res[sp] = evaluate(model, rows, sig, a.mode, n_pause, show=3)
        if a.audit:
            res[sp]["audit"] = attention_audit(model, rows[:50], sig, a.mode, n_pause)
    print(json.dumps(res, indent=1))
    out = Path(a.ckpt).with_suffix(f".eval_{a.mode}.json")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
