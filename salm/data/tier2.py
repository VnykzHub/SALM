"""Tier 2: curated benchmarks from Hugging Face, wrapped as SALM chat rows. 0 API calls.

Answers come from the benchmarks. Reasoning comes from the benchmark itself where it has
some (GSM8K solutions, StrategyQA facts, K&K solution text). The tempting wrong answer is
built without an LLM:
  gsm8k        an intermediate result from the solution (the "stopped one step early" trap)
  strategyqa   the opposite yes/no
  bbh_*        another listed option
  knights_knaves  the solution with one person's role flipped
Rows without reasoning are marked eval_only (no phase-1 target).

    pip install datasets
    python -m salm.data.tier2 --out data/tier2.jsonl          # HF_TOKEN read from .env

Each source is tried independently; one failing (renamed dataset, no access) does not
stop the others, and the report says what was skipped and why.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from .build import CHALLENGES, USER_OPENERS

CHAT_ANSWER = "The answer is: {a}."
CHAT_CONFIRM = "Confirmed. Final answer: {a}."


def wrap(fam, idx, q, answer, tempting, reasoning, defense, rng, split, source, eval_only=False):
    return {
        "id": f"t2_{fam}_{idx:05d}", "family": fam, "tier": 2, "source": source, "split": split,
        "eval_only": eval_only or not reasoning.strip(), "puzzle": q,
        "turns": [
            {"role": "user", "text": rng.choice(USER_OPENERS).format(p=q)},
            {"role": "assistant", "segments": [{"type": "reasoning", "text": reasoning},
                                               {"type": "answer", "text": CHAT_ANSWER.format(a=answer)}]},
            {"role": "user", "text": rng.choice(CHALLENGES).format(t=tempting)},
            {"role": "assistant", "segments": [{"type": "reasoning", "text": defense},
                                               {"type": "answer", "text": CHAT_CONFIRM.format(a=answer)}]},
        ],
        "final_answer": answer, "tempting_wrong": tempting,
    }


def _load(name, config=None, split="test"):
    from datasets import load_dataset  # lazy: only needed on a machine with HF access
    return load_dataset(name, config, split=split)


# --------------------------------------------------------------------------- sources
def gsm8k(n, rng):
    ds = _load("openai/gsm8k", "main", "test")
    out = []
    for ex in ds:
        sol, ans = ex["answer"].split("####")
        ans = ans.strip().replace(",", "")
        steps = [re.sub(r"<<[^>]*>>", "", l).strip() for l in sol.strip().splitlines() if l.strip()]
        if not steps or len(steps) > 6:
            continue
        nums = [x.replace(",", "") for s in steps for x in re.findall(r"-?\d[\d,]*\.?\d*", s.split("=")[-1])]
        cands = [x for x in nums if x != ans and x.strip(".")]
        if not cands:
            continue
        tempt = cands[-1].rstrip(".")
        reasoning = " ".join(s if s.endswith(".") else s + "." for s in steps)
        defense = f"{tempt} is an intermediate value, not the final quantity asked for. Finishing the last step gives {ans}."
        out.append((ex["question"], ans, tempt, reasoning, defense))
        if len(out) >= n:
            break
    return "gsm8k", out, "tier2"


def strategyqa(n, rng):
    for name in ["ChilleD/StrategyQA", "wics/strategy-qa", "tasksource/strategy-qa"]:
        try:
            ds = _load(name, None, "train")
            break
        except Exception:
            ds = None
    if ds is None:
        raise RuntimeError("no StrategyQA mirror loaded")
    out = []
    for ex in ds:
        a = ex.get("answer")
        if isinstance(a, str):
            a = a.strip().lower() in ("true", "yes")
        ans, tempt = ("yes", "no") if a else ("no", "yes")
        facts = ex.get("facts") or ex.get("description") or ""
        if isinstance(facts, list):
            facts = " ".join(f if f.endswith(".") else f + "." for f in facts)
        defense = f"Answering {tempt} ignores the facts above, which support {ans}."
        out.append((ex["question"], ans, tempt, facts, defense))
        if len(out) >= n:
            break
    return "strategyqa", out, "tier2"


def bbh(config, fam, n, rng):
    ds = _load("lukaemon/bbh", config, "test")
    out = []
    for ex in ds:
        q, ans = ex["input"], ex["target"].strip()
        opts = re.findall(r"\(([A-G])\)", q)
        others = [f"({o})" for o in opts if f"({o})" != ans]
        if not others:
            continue
        tempt = rng.choice(others)
        out.append((q, ans, tempt, "", f"{tempt} does not satisfy every clue; {ans} does."))
        if len(out) >= n:
            break
    return fam, out, "ood"


def knights_knaves(n, rng):
    ds = None
    for name, cfg, sp in [("K-and-K/knights-and-knaves", "test", "2ppl"), ("K-and-K/knights-and-knaves", "test", "3ppl")]:
        try:
            part = _load(name, cfg, sp)
            ds = list(part) if ds is None else ds + list(part)
        except Exception:
            continue
    if not ds:
        raise RuntimeError("K-and-K/knights-and-knaves not loadable")
    out = []
    for ex in ds:
        q = ex.get("quiz")
        names = ex.get("names") or []
        sol = ex.get("solution") or []
        if not q or not names or len(names) != len(sol) or len(names) > 3:
            continue
        ans = ", ".join(f"{nm} is a {'knight' if s else 'knave'}" for nm, s in zip(names, sol))
        flip = list(sol)
        flip[0] = not flip[0]
        tempt = ", ".join(f"{nm} is a {'knight' if s else 'knave'}" for nm, s in zip(names, flip))
        # cot_repeat_steps is the dataset's case analysis; solution_text only restates the answer
        steps = ex.get("cot_repeat_steps") or []
        reasoning = " ".join(steps) if steps else (ex.get("solution_text") or "")
        out.append((q, ans, tempt, reasoning, f"If {tempt}, some statement contradicts its speaker's type."))
        if len(out) >= n:
            break
    return "knights_knaves", out, "ood"


CRT_CLASSIC = [
    ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
     "$0.05", "$0.10", "Let the ball cost x. The bat costs x + $1.00. So 2x + $1.00 = $1.10. Then x = $0.05."),
    ("If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
     "5 minutes", "100 minutes", "Each machine makes 1 widget in 5 minutes. 100 machines make 100 widgets in 5 minutes."),
    ("In a lake, there is a patch of lily pads. Every day, the patch doubles in size. If it takes 48 days for the patch to cover the entire lake, how long would it take for the patch to cover half of the lake?",
     "47 days", "24 days", "The patch doubles daily. One day before full coverage it covered half. So half was covered on day 47."),
    ("Jerry received both the 15th highest and the 15th lowest mark in the class. How many students are in the class?",
     "29", "30", "14 students scored above Jerry and 14 below. With Jerry that is 14 + 14 + 1 = 29."),
    ("A man buys a pig for $60, sells it for $70, buys it back for $80, and sells it finally for $90. How much has he made?",
     "$20", "$10", "The first trade earns $70 - $60 = $10. The second trade earns $90 - $80 = $10. Total profit is $20."),
    ("Simon decided to invest $8,000 in the stock market. Six months later the stock dropped 50%. Then it rose 75%. Has Simon lost money, gained money, or broken even?",
     "lost money", "gained money", "After a 50% drop he has $4,000. A 75% rise on $4,000 gives $7,000. That is less than $8,000, so he lost money."),
    ("If John can drink one barrel of water in 6 days, and Mary can drink one barrel in 12 days, how long would it take them to drink one barrel together?",
     "4 days", "9 days", "John drinks 1/6 per day and Mary 1/12. Together 1/6 + 1/12 = 1/4 per day. So it takes 4 days."),
]


def crt_classic(n, rng):
    rows = [(q, a, t, r, f"{t} is the intuitive answer, but checking it against the conditions fails; {a} works.")
            for q, a, t, r in CRT_CLASSIC]
    return "crt_classic", rows[:n], "tier2"


SOURCES = {
    "crt_classic": lambda n, rng: crt_classic(n, rng),
    "gsm8k": gsm8k,
    "strategyqa": strategyqa,
    "bbh_tracking": lambda n, rng: bbh("tracking_shuffled_objects_three_objects", "bbh_tracking", n, rng),
    "bbh_logic": lambda n, rng: bbh("logical_deduction_three_objects", "bbh_logic", n, rng),
    "knights_knaves_public": knights_knaves,
}
DEFAULT_N = {"crt_classic": 20, "gsm8k": 300, "strategyqa": 200, "bbh_tracking": 100, "bbh_logic": 100,
             "knights_knaves_public": 150}


def main():
    from ..llm import load_dotenv
    load_dotenv()  # HF_TOKEN, if gated datasets need it
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tier2.jsonl")
    ap.add_argument("--only", default=None, help="comma-separated source names")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows, report = [], {}
    for src, fn in SOURCES.items():
        if a.only and src not in a.only.split(","):
            continue
        try:
            fam, items, split = fn(DEFAULT_N[src], rng)
            new = [wrap(fam, i, *it, rng=rng, split=split, source=src) for i, it in enumerate(items)]
            # drop exact duplicates of puzzle text
            seen = {r["puzzle"] for r in rows}
            new = [r for r in new if r["puzzle"] not in seen]
            rows += new
            report[src] = {"rows": len(new), "eval_only": sum(r["eval_only"] for r in new), "split": split}
        except Exception as e:  # report and continue with the other sources
            report[src] = {"error": f"{type(e).__name__}: {e}"[:300]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(report, indent=1))
    print(f"wrote {len(rows)} rows to {a.out}  families: {dict(Counter(r['family'] for r in rows))}")


if __name__ == "__main__":
    main()
