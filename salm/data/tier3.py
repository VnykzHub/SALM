"""Tier 3: novel seed puzzles from an LLM, verified by executed solver + a fresh solve.

API usage is kept minimal on purpose:
  * In-distribution reasoning comes from Tier-1 templates and the signal writer (0 calls).
  * OOD val families (knights_knaves, river_crossing) are generated programmatically by
    Tier 1 with solver-checked reasoning (0 calls).
  * The API is used only for a small set of NOVEL puzzle structures (default 100
    accepted), plus, optionally, reasoning for rows the writer could not verify.
  * Hard cap, disk cache and dry run come from salm.llm.CachedLLM. Dry run is the default.

    python -m salm.data.tier3 --plan                      # estimate only, no network
    DEEPSEEK_API_KEY=... python -m salm.data.tier3 --run --n-accept 100 --max-calls 400

Acceptance (all must hold):
  1. JSON parses and has puzzle, solver_code, answer, tempting, reasoning
  2. solve() runs in a separate isolated python process (5 s timeout) and str(solve())
     equals the stated answer
  3. a second call at temperature 0, shown only the puzzle, ends with the same answer
  4. the puzzle is not a near-duplicate of one already accepted or of Tier-1 data
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from ..llm import CachedLLM

# Structures deliberately outside the 8 Tier-1 train families and the 2 OOD families.
SEED_FAMILIES = ["calendar_reasoning", "clock_angles", "counting_combinatorics", "probability_simple",
                 "unit_conversion_trap", "percent_change_trap"]

GEN_PROMPT = """Generate one new puzzle of type "{family}" (variation #{i}).
Requirements:
- The puzzle must have a single exact answer that a careless solver gets wrong.
- Give a Python function `solve()` using only the standard library that computes the exact answer and returns it as a string, formatted exactly like "answer".
- Give step-by-step reasoning as short sentences, each ending with a period.
Return only JSON with keys: "puzzle", "solver_code", "answer", "tempting", "reasoning"."""

CHECK_PROMPT = """Solve the puzzle. Think briefly, then give the final line exactly as
ANSWER: <answer>

Puzzle: {puzzle}"""


SAFE_IMPORTS = {"math", "fractions", "itertools", "functools", "collections", "decimal", "statistics",
                "datetime", "calendar", "re", "string", "operator", "heapq", "bisect"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
                "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help"}


def solver_is_safe(code: str) -> bool:
    """Static check before running LLM-written code on the user's machine: only pure-compute
    stdlib imports, no file/process/network access, no dynamic code or dunder tricks."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] not in SAFE_IMPORTS for a in node.names):
            return False
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] not in SAFE_IMPORTS:
            return False
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    return True


def run_solver(code: str, timeout=5.0) -> str | None:
    """Execute solver code in a fresh, isolated interpreter (-I, empty temp cwd, timeout),
    only after the static safety check passes."""
    if not solver_is_safe(code):
        return None
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "solver.py"
        src.write_text(code + "\n\nprint(str(solve()))\n", encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", "-X", "utf8", str(src)], cwd=d, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None


def norm(a: str) -> str:
    return re.sub(r"[\s,]+", "", str(a)).rstrip(".").lower()


def shingles(t, n=5):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}


_FORMS = [
    ("time", re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")),
    ("fraction", re.compile(r"-?\b\d+/\d+\b")),
    ("percent", re.compile(r"-?\d+(?:\.\d+)?%")),
    ("money", re.compile(r"\$\d[\d,]*(?:\.\d+)?")),
    ("number", re.compile(r"-?\b\d+(?:\.\d+)?\b")),
]
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]


def answer_form(a: str):
    a = str(a).strip()
    for name, pat in _FORMS:
        if pat.fullmatch(a):
            return name
    if a.lower() in _DAYS:
        return "day"
    if a.lower() in _MONTHS:
        return "month"
    return "word"


def _candidates(text: str, form: str):
    if form in ("day", "month"):
        vocab = _DAYS if form == "day" else _MONTHS
        return [w.capitalize() for w in re.findall(r"[A-Za-z]+", text or "") if w.lower() in vocab]
    pats = dict(_FORMS)
    if form in pats:
        return pats[form].findall(text or "")
    return []


def _plausible(cand: str, answer: str, form: str) -> bool:
    """For numeric forms, a trap within 0.1x..10x of the answer (or near 0 when the answer
    is 0); numbers that merely appear early in prose are rejected."""
    if form not in ("number", "percent", "money"):
        return True
    f = lambda x: float(re.sub(r"[$,%]", "", x))
    try:
        c, a = abs(f(cand)), abs(f(answer))
    except ValueError:
        return False
    if a == 0:
        return c <= 100
    return 0.1 <= c / a <= 10


def fix_tempting(answer: str, tempting: str, reasoning: str) -> str | None:
    """Make the tempting-wrong field a short value with the SAME FORM as the answer
    (time, fraction, percent, money, number, weekday, month) and different from it.
      1. the field as is, if short and same form
      2. the text before a " (" note, if that is short and same form
      3. the FIRST same-form value in the tempting text (prose usually leads with it)
      4. the first same-form value in the reasoning that differs from the answer
    None -> drop the row rather than keep a mismatched trap."""
    form = answer_form(answer)
    t = str(tempting).strip().rstrip(".")
    for cand in (t, t.split(" (")[0].strip()):
        if cand and len(cand) <= 20 and norm(cand) != norm(answer) and (form == "word" or answer_form(cand) == form):
            return cand
    for src in (t, reasoning):
        for c in _candidates(src, form):
            if norm(c) != norm(answer) and _plausible(c, answer, form):
                return c
    return None


def generate_seeds(llm: CachedLLM, n_accept=100, families=SEED_FAMILIES, oversample=2.5, existing=(),
                   out_acc=None, out_stats=None):
    """out_acc / out_stats, if given, are filled in place so a caller keeps partial
    results when the call cap is hit mid-run."""
    per_fam = math.ceil(n_accept / len(families))
    max_tries = math.ceil(per_fam * oversample)
    accepted = out_acc if out_acc is not None else []
    stats = out_stats if out_stats is not None else {}
    stats.update({"gen_calls": 0, "check_calls": 0, "bad_json": 0, "solver_fail": 0,
                  "checker_disagree": 0, "near_dup": 0, "accepted": 0})
    seen = [shingles(t) for t in existing]
    for fam in families:
        got = 0
        for i in range(max_tries):
            if got >= per_fam:
                break
            out = llm.chat([{"role": "user", "content": GEN_PROMPT.format(family=fam, i=i)}],
                           temperature=0.9, sample_idx=i, json_mode=True)
            stats["gen_calls"] += 1
            if out is None:          # dry run: assume this candidate reaches the checker
                stats["check_calls"] += 1
                continue
            try:
                c = json.loads(out)
                assert all(k in c for k in ("puzzle", "solver_code", "answer", "tempting", "reasoning"))
            except Exception:
                stats["bad_json"] += 1
                continue
            if norm(run_solver(c["solver_code"]) or "__none__") != norm(c["answer"]):
                stats["solver_fail"] += 1
                continue
            sh = shingles(c["puzzle"])
            if any(len(sh & s) / max(len(sh | s), 1) > 0.6 for s in seen):
                stats["near_dup"] += 1
                continue
            fresh = llm.chat([{"role": "user", "content": CHECK_PROMPT.format(puzzle=c["puzzle"])}], temperature=0.0)
            stats["check_calls"] += 1
            m = re.search(r"ANSWER:\s*(.+)\s*$", fresh or "", re.M)
            if not m or norm(m.group(1)) != norm(c["answer"]):
                stats["checker_disagree"] += 1
                continue
            reasoning = c["reasoning"] if isinstance(c["reasoning"], str) else " ".join(map(str, c["reasoning"]))
            tempt = fix_tempting(c["answer"], c["tempting"], reasoning)
            if tempt is None:
                stats["bad_tempting"] = stats.get("bad_tempting", 0) + 1
                continue
            seen.append(sh)
            accepted.append({"family": fam, "puzzle": c["puzzle"], "answer": str(c["answer"]),
                             "tempting": tempt, "reasoning": reasoning, "tier": 3})
            got += 1
            stats["accepted"] += 1
    return accepted, stats


def plan(n_accept, max_calls, families=SEED_FAMILIES, accept_rate=0.4, oversample=2.5):
    per_fam = math.ceil(n_accept / len(families))
    worst_gen = math.ceil(per_fam * oversample) * len(families)
    exp_gen = math.ceil(n_accept / accept_rate)
    exp_check = math.ceil(exp_gen * 0.6)  # only candidates whose solver passes reach the checker
    return {
        "in_distribution_reasoning": "Tier-1 + signal writer: 0 calls",
        "ood_val_reasoning": "Tier-1 programmatic knights_knaves / river_crossing: 0 calls",
        "novel_seed_puzzles": n_accept,
        "expected_calls": {"generate": exp_gen, "check": exp_check, "total": exp_gen + exp_check},
        "worst_case_calls": {"generate": worst_gen, "check": worst_gen, "total": 2 * worst_gen},
        "hard_cap": max_calls,
        "expected_tokens": {"prompt": (exp_gen + exp_check) * 250, "completion": exp_gen * 700 + exp_check * 300},
        "note": f"assumes ~{int(accept_rate * 100)}% acceptance; the cap stops the run regardless",
    }


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true", help="print the estimate; no network")
    g.add_argument("--dry-run", action="store_true", help="walk the pipeline against the cache; no network")
    g.add_argument("--run", action="store_true", help="make real calls (needs DEEPSEEK_API_KEY)")
    g.add_argument("--repair", action="store_true", help="fix tempting fields in an existing --out file; no calls")
    ap.add_argument("--n-accept", type=int, default=100)
    ap.add_argument("--max-calls", type=int, default=400)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--cache", default="api_cache")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/tier3.jsonl")
    a = ap.parse_args()
    if a.repair:
        rows = [json.loads(l) for l in open(a.out, encoding="utf-8")]
        kept = []
        for r in rows:
            t = fix_tempting(r["answer"], r["tempting"], r["reasoning"])
            if t is not None:
                kept.append({**r, "tempting": t})
        with open(a.out, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
        changed = sum(1 for k in kept if k["tempting"] != next(r["tempting"] for r in rows if r is not k and r.get("puzzle") == k.get("puzzle")))
        print(f"repair: {len(rows)} rows in, {len(kept)} kept, {changed} tempting fields replaced")
        return
    print(json.dumps(plan(a.n_accept, a.max_calls), indent=1))
    if a.plan:
        return
    llm = CachedLLM(a.cache, a.max_calls, a.model, dry_run=not a.run)
    existing = []
    for name in ("train", "test_in", "ood"):
        p = Path(a.data) / f"{name}.jsonl"
        if p.exists():
            existing += [json.loads(l)["puzzle"] for l in open(p)]
    from ..llm import BudgetExceeded
    acc, stats = [], {}
    try:
        acc, stats = generate_seeds(llm, a.n_accept, existing=existing, out_acc=acc, out_stats=stats)
    except BudgetExceeded as e:  # keep what was accepted before the cap
        print(f"stopped: {e}")
    print(json.dumps({"stats": stats, "llm": llm.report()}, indent=1))
    if a.run:
        with open(a.out, "w", encoding="utf-8") as f:
            for i, r in enumerate(acc):
                f.write(json.dumps({**r, "id": f"tier3_{r['family']}_{i:05d}"}) + "\n")
        print(f"wrote {len(acc)} rows to {a.out}")


if __name__ == "__main__":
    main()
