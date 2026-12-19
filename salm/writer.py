"""Signal writer: phase-1 SALM used as a verified reasoning generator (data augmentation).

One writer conditioned on ALL signals (not one per signal type), because reasoning needs
cross-signal relations. It is exactly the phase-1 model: bytes + signals -> reasoning + answer.

Pipeline (no API calls anywhere in this module):
  1. new puzzles with known answers (fresh Tier-1 samples, or Tier-2 benchmark items)
  2. writer samples k reasoning traces at temperature T
  3. accept a trace only if its stated answer matches the known answer      (free)
  4. optional self-consistency: also require a majority of the k samples to agree
  5. optional self-distillation: fine-tune the writer on accepted rows, repeat

Scope boundary, enforced in code: the writer only produces reasoning for families it was
trained on. Rows from any other family (e.g. the OOD val families) are refused, because
the writer can only recombine reasoning shapes it has seen; those need curated sources
or an API seed.

    python -m salm.writer --ckpt runs/B/phase1.pt --data data --n-per-family 100 --k 5 --rounds 1
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch

from .data.families import TRAIN_FAMILIES
from .evaluate import extract_answer, generate, reasoning_text


class SignalWriter:
    def __init__(self, model, extractor=None, families=TRAIN_FAMILIES, n_pause=6, max_new=400):
        self.model, self.extractor = model, extractor
        self.families = set(families)
        self.n_pause, self.max_new = n_pause, max_new

    def signals_for(self, row, sig_cache=None):
        if sig_cache is not None and row["id"] in sig_cache:
            return sig_cache[row["id"]]
        if self.extractor is None:
            raise ValueError("no cached signals and no extractor for new puzzle " + row["id"])
        return self.extractor.extract(row)

    def generate(self, row, signals, temp=0.8, gen=None):
        new, ans = generate(self.model, row, signals, mode="phase1", n_pause=self.n_pause,
                            max_new=self.max_new, sample=temp > 0, temp=max(temp, 1e-4), gen=gen)
        return reasoning_text(new), extract_answer(ans)


def writer_generate_verified(writer, row, signals, answer, k=5, temp=0.8, self_consistency=False, seed=0):
    """Sample k traces; keep those whose conclusion equals the known answer.

    Strict match on the extracted answer (the doc used `answer in out`, which accepts
    "$0.05" inside "$0.055"). Duplicate traces are collapsed. With self_consistency, the
    majority answer over the k samples must also be the known answer, which filters out
    rows where the writer is right only by luck.
    """
    if row["family"] not in writer.families:
        raise ValueError(f"writer was not trained on family {row['family']!r}; "
                         "use curated reasoning or an API seed for it")
    gen = torch.Generator().manual_seed(seed)
    traces, answers = [], []
    for _ in range(k):
        reasoning, out = writer.generate(row, signals, temp=temp, gen=gen)
        answers.append(out)
        if out == answer and reasoning.strip():
            traces.append(reasoning.strip())
    stats = {"k": k, "n_correct": len(traces), "majority": Counter(answers).most_common(1)[0][0] if answers else None}
    if self_consistency and stats["majority"] != answer:
        return [], stats
    return list(dict.fromkeys(traces)), stats


def with_reasoning(row, reasoning, tag):
    """Copy a row, swapping in writer-generated first-turn reasoning. The defense turn is
    kept from the source (writer only narrates turn 1)."""
    new = json.loads(json.dumps(row))
    new["turns"][1]["segments"][0]["text"] = reasoning
    new["id"] = f"{row['id']}__{tag}"
    new["tier"] = "writer"
    return new


def augment(writer, rows, sig_cache=None, k=5, temp=0.8, self_consistency=False, max_per_row=2):
    accepted, log = [], Counter()
    for i, r in enumerate(rows):
        if r["family"] not in writer.families:
            log["refused_unseen_family"] += 1
            continue
        sig = writer.signals_for(r, sig_cache)
        traces, st = writer_generate_verified(writer, r, sig, r["final_answer"], k, temp, self_consistency, seed=i)
        log["rows"] += 1
        log["samples"] += k
        log["correct_samples"] += st["n_correct"]
        if traces:
            log["rows_accepted"] += 1
        for j, t in enumerate(traces[:max_per_row]):
            accepted.append(with_reasoning(r, t, f"w{j}"))
            if sig_cache is not None:
                sig_cache[accepted[-1]["id"]] = sig
    return accepted, dict(log)


def distill(writer, rows, sig_cache, rounds=1, k=5, temp=0.8, epochs=1, bs=16, lr=1e-4,
            self_consistency=False, base_rows=(), max_steps=None):
    """generate -> verify -> fine-tune on (base_rows + accepted) -> repeat.

    Improves the writer within its families; it does not add family coverage.
    """
    from .train import train_phase
    history, all_acc, seen = [], [], set()
    for rd in range(rounds):
        acc, log = augment(writer, rows, sig_cache, k, temp, self_consistency)
        for r in acc:  # keep traces that are new across rounds
            key = (r["id"].rsplit("__", 1)[0], r["turns"][1]["segments"][0]["text"])
            if key not in seen:
                seen.add(key)
                r["id"] = f"{r['id']}_r{rd}"
                if sig_cache is not None:
                    sig_cache[r["id"]] = sig_cache[r["id"].rsplit("_r", 1)[0]]
                all_acc.append(r)
        log["new_unique"] = len(all_acc)
        log["round"] = rd
        log["accept_rate"] = log.get("rows_accepted", 0) / max(log.get("rows", 1), 1)
        history.append(log)
        print(f"[distill] round {rd}: {log}", flush=True)
        if not acc:
            break
        train_phase(writer.model, list(base_rows) + all_acc, sig_cache, 1, epochs, bs, lr,
                    writer.n_pause, max_steps=max_steps, log_every=10 ** 9)
    return all_acc, history


def fresh_puzzles(n_per_family, seed, exclude_puzzles, families=TRAIN_FAMILIES):
    """New same-family puzzles with solver-verified answers, deduped against existing data."""
    from .data.build import sample_and_verify, to_row
    rng = random.Random(seed)
    out = []
    for fam in families:
        pzs, _ = sample_and_verify(fam, n_per_family * 3, rng)
        pzs = [p for p in pzs if p.puzzle not in exclude_puzzles][:n_per_family]
        out += [dict(to_row(p, i, rng), id=f"{fam}_aug{seed}_{i:05d}", split="aug") for i, p in enumerate(pzs)]
    return out


def main():
    from .data.build import load
    from .signals import load_extractor, load_signal_cache
    from .train import load_ckpt
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="phase-1 checkpoint (the writer)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/writer_aug.jsonl")
    ap.add_argument("--n-per-family", type=int, default=100)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--self-consistency", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_ckpt(a.ckpt, device)
    data = load(Path(a.data))
    sig = load_signal_cache(Path(a.data) / "signals.pkl")
    ex = load_extractor(Path(a.data) / "extractor.pkl")
    writer = SignalWriter(model, ex, families=ex.fam_names)
    seen = {r["puzzle"] for rows in data.values() for r in rows}
    rows = fresh_puzzles(a.n_per_family, a.seed, seen)  # Tier-1 generators: only templated families
    acc, hist = distill(writer, rows, sig, a.rounds, a.k, a.temp, self_consistency=a.self_consistency,
                        base_rows=data["train"])
    with open(a.out, "w") as f:
        for r in acc:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(hist, indent=1))


if __name__ == "__main__":
    main()
