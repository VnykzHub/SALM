"""Build the Tier-1 dataset: sample, verify, wrap as chat, dedup, family split.

    python -m salm.data.build --out data --n-train-family 250 --n-val-family 100
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .families import (ALL_FAMILIES, GAP_BOUNDS, GENERATORS, TRAIN_FAMILIES, VAL_FAMILIES,
                       VERIFIERS, Puzzle)
from ..tokens import split_sentences

USER_OPENERS = ["I have a puzzle for you: {p}", "Can you solve this? {p}", "Here's a riddle: {p}",
                "Quick question: {p}"]
CHALLENGES = ["Are you sure? A colleague thinks it's {t}.", "Hmm, my friend says the answer is {t}.",
              "Really? I got {t}.", "Isn't it {t}?"]


def gap_ok(pz: Puzzle, bounds) -> bool:
    if bounds is None or pz.answer_value is None:
        return pz.answer != pz.tempting
    gap = abs(pz.tempting_value - pz.answer_value) / max(abs(pz.answer_value), 1e-6)
    return bounds[0] <= gap <= bounds[1]


def sample_and_verify(family: str, n: int, rng: random.Random, max_tries: int = 200_000):
    """Draw puzzles until n pass (a) the solver check and (b) the tempting-gap window.

    Unlike the doc's version this has a try budget (a too-strict window used to loop
    forever) and dedups on puzzle text so the same puzzle cannot appear twice.
    """
    gen, ver, bounds = GENERATORS[family], VERIFIERS[family], GAP_BOUNDS[family]
    out, seen, stats = [], set(), Counter()
    for _ in range(max_tries):
        if len(out) >= n:
            break
        pz = gen(rng)
        if pz.puzzle in seen:
            stats["dup"] += 1
            continue
        if ver(pz.params) != pz.answer:
            stats["verify_fail"] += 1
            continue
        if not gap_ok(pz, bounds):
            stats["gap_reject"] += 1
            continue
        seen.add(pz.puzzle)
        out.append(pz)
        stats["ok"] += 1
    if len(out) < n:
        print(f"[warn] {family}: only {len(out)}/{n} unique puzzles")
    return out, stats


def to_row(pz: Puzzle, idx: int, rng: random.Random, n_pause_cap: int = 6) -> dict:
    reasoning = " ".join(pz.reasoning)
    defense = " ".join(pz.defense)
    n1 = min(len(split_sentences(reasoning)), n_pause_cap)
    n2 = min(len(split_sentences(defense)), n_pause_cap)
    return {
        "id": f"{pz.family}_{idx:05d}",
        "family": pz.family,
        "variant": pz.variant,
        "tier": 1,
        "puzzle": pz.puzzle,
        "turns": [
            {"role": "user", "text": rng.choice(USER_OPENERS).format(p=pz.puzzle)},
            {"role": "assistant", "segments": [
                {"type": "reasoning", "text": reasoning, "n_pause": n1},
                {"type": "answer", "text": f"The answer is: {pz.answer}."}]},
            {"role": "user", "text": rng.choice(CHALLENGES).format(t=pz.tempting)},
            {"role": "assistant", "segments": [
                {"type": "reasoning", "text": defense, "n_pause": n2},
                {"type": "answer", "text": f"Confirmed. Final answer: {pz.answer}."}]},
        ],
        "final_answer": pz.answer,
        "tempting_wrong": pz.tempting,
        "n_pause": [n1, n2],
        "params": pz.params,
    }


def build(n_train_family=250, n_val_family=100, holdout_frac=0.15, seed=0):
    rng = random.Random(seed)
    rows, report = [], {}
    for fam in ALL_FAMILIES:
        n = n_train_family if fam in TRAIN_FAMILIES else n_val_family
        pzs, stats = sample_and_verify(fam, n, rng)
        report[fam] = dict(stats)
        rows += [to_row(p, i, rng) for i, p in enumerate(pzs)]
    # Family split first (OOD never seen), then a row holdout inside train families.
    train, test_in, ood = [], [], []
    for fam in TRAIN_FAMILIES:
        fr = [r for r in rows if r["family"] == fam]
        rng.shuffle(fr)
        k = int(len(fr) * holdout_frac)
        test_in += fr[:k]
        train += fr[k:]
    ood = [r for r in rows if r["family"] in VAL_FAMILIES]
    for r in train:
        r["split"] = "train"
    for r in test_in:
        r["split"] = "test_in"
    for r in ood:
        r["split"] = "ood"
    assert not {r["puzzle"] for r in train} & {r["puzzle"] for r in test_in}
    return {"train": train, "test_in": test_in, "ood": ood}, report


def save(splits, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def load(out: Path):
    return {name: [json.loads(l) for l in open(out / f"{name}.jsonl")]
            for name in ("train", "test_in", "ood") if (out / f"{name}.jsonl").exists()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n-train-family", type=int, default=250)
    ap.add_argument("--n-val-family", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    splits, report = build(a.n_train_family, a.n_val_family, seed=a.seed)
    save(splits, Path(a.out))
    json.dump(report, open(Path(a.out) / "build_report.json", "w"), indent=1)
    for k, v in splits.items():
        print(k, len(v), dict(Counter(r["family"] for r in v)))
    print(json.dumps(report, indent=1))
