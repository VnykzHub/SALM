"""Merge Tier 1 (data/), Tier 2 (data/tier2.jsonl) and Tier 3 (data/tier3.jsonl) into one
family-split dataset (default: data_full/).

Placement, keeping the experiment's rule that OOD families are never trained on:
  train / test_in  Tier-1 train families; Tier-2 gsm8k + strategyqa; Tier-3 seed families.
                   New families get the same 15% row holdout as Tier 1.
  test_in only     Tier-2 crt_classic (7 original CRT wordings: template -> real transfer).
  ood              Tier-1 knights_knaves + river_crossing; Tier-2 public knights_knaves and
                   BBH (eval-only, no reasoning).
Rows without reasoning (eval_only) never enter train. Puzzles are deduped across tiers.

    python -m salm.data.merge --out data_full
    python -m salm.signals --data data_full
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .build import CHALLENGES, USER_OPENERS, load, save
from .families import VAL_FAMILIES
from ..tokens import split_sentences

OOD_FAMILIES = set(VAL_FAMILIES) | {"bbh_tracking", "bbh_logic"}
TEST_ONLY_FAMILIES = {"crt_classic"}


def tier3_to_chat(r: dict, rng) -> dict:
    reasoning = r["reasoning"].strip()
    defense = (f"{r['tempting']} comes from a common slip in this kind of problem. "
               f"Redoing the computation carefully gives {r['answer']}.")
    return {
        "id": r.get("id") or f"tier3_{r['family']}", "family": r["family"], "tier": 3, "puzzle": r["puzzle"],
        "turns": [
            {"role": "user", "text": rng.choice(USER_OPENERS).format(p=r["puzzle"])},
            {"role": "assistant", "segments": [
                {"type": "reasoning", "text": reasoning, "n_pause": min(len(split_sentences(reasoning)), 6)},
                {"type": "answer", "text": f"The answer is: {r['answer']}."}]},
            {"role": "user", "text": rng.choice(CHALLENGES).format(t=r["tempting"])},
            {"role": "assistant", "segments": [
                {"type": "reasoning", "text": defense, "n_pause": 2},
                {"type": "answer", "text": f"Confirmed. Final answer: {r['answer']}."}]},
        ],
        "final_answer": r["answer"], "tempting_wrong": r["tempting"],
    }


def read_jsonl(p: Path):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def merge(data_dir="data", out="data_full", holdout_frac=0.15, seed=0):
    rng = random.Random(seed)
    data_dir = Path(data_dir)
    t1 = load(data_dir)
    t2 = read_jsonl(data_dir / "tier2.jsonl")
    t3 = [tier3_to_chat(r, rng) for r in read_jsonl(data_dir / "tier3.jsonl")]
    splits = {"train": list(t1["train"]), "test_in": list(t1["test_in"]), "ood": list(t1["ood"])}
    seen = {r["puzzle"] for rows in splits.values() for r in rows}
    extra = []
    for r in t2 + t3:
        if r["puzzle"] in seen:
            continue
        seen.add(r["puzzle"])
        extra.append(r)
    by_fam = {}
    for r in extra:
        by_fam.setdefault(r["family"], []).append(r)
    for fam, rows in sorted(by_fam.items()):
        if fam in OOD_FAMILIES:
            splits["ood"] += [dict(r, split="ood") for r in rows]
            continue
        if fam in TEST_ONLY_FAMILIES:
            splits["test_in"] += [dict(r, split="test_in") for r in rows]
            continue
        trainable = [r for r in rows if not r.get("eval_only")]
        rng.shuffle(trainable)
        k = max(1, int(len(trainable) * holdout_frac)) if len(trainable) > 3 else 0
        splits["test_in"] += [dict(r, split="test_in") for r in trainable[:k]]
        splits["train"] += [dict(r, split="train") for r in trainable[k:]]
    assert not {r["family"] for r in splits["train"]} & OOD_FAMILIES
    ids = Counter(r["id"] for rows in splits.values() for r in rows)
    assert max(ids.values()) == 1, [i for i, c in ids.items() if c > 1][:5]
    save(splits, Path(out))
    report = {k: dict(Counter(r["family"] for r in v)) for k, v in splits.items()}
    report["sizes"] = {k: len(v) for k, v in splits.items()}
    json.dump(report, open(Path(out) / "merge_report.json", "w"), indent=1)
    return splits, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data_full")
    a = ap.parse_args()
    _, rep = merge(a.data, a.out)
    print(json.dumps(rep, indent=1))
