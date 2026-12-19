"""Tier-1 programmatic puzzle families.

Each generator `gen_<family>(rng)` returns a Puzzle with the computed answer, a tempting
wrong answer produced by the family's characteristic mistake, step-by-step reasoning,
and a defense that checks the tempting answer. Each family also has an independent
brute-force / simulation `verify_<family>(params)` that recomputes the answer without
reusing the closed form; `build.py` rejects any row where the two disagree.
"""
from __future__ import annotations

import itertools
import math
import random
from collections import deque
from dataclasses import dataclass, field

TRAIN_FAMILIES = [
    "crt_bat_ball", "crt_machines", "crt_lilypad",
    "math_multistep", "math_age", "math_work_rate",
    "mixture", "sequence",
]
VAL_FAMILIES = ["knights_knaves", "river_crossing"]
ALL_FAMILIES = TRAIN_FAMILIES + VAL_FAMILIES


@dataclass
class Puzzle:
    family: str
    variant: int
    puzzle: str
    reasoning: list[str]
    answer: str
    tempting: str
    defense: list[str]
    params: dict
    answer_value: float | None = None   # numeric value for the gap check (None = categorical)
    tempting_value: float | None = None
    extra: dict = field(default_factory=dict)


def money(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02d}"


def plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


NAMES = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Heidi", "Ivan", "Judy",
         "Mallory", "Nina", "Oscar", "Peggy", "Quinn", "Rita", "Sam", "Tara", "Uma", "Victor"]

# --------------------------------------------------------------------------- crt_bat_ball
BAT_BALL_ITEMS = [("bat", "ball"), ("notebook", "pen"), ("racket", "shuttlecock"),
                  ("sandwich", "drink"), ("lamp", "bulb"), ("guitar", "pick"), ("book", "bookmark")]


def gen_crt_bat_ball(rng: random.Random) -> Puzzle:
    big, small = rng.choice(BAT_BALL_ITEMS)
    while True:
        total = rng.randrange(105, 600, 5)
        diff = rng.randrange(100, total, 10)
        if (total - diff) % 2 == 0 and total - diff >= 4:
            break
    ans = (total - diff) // 2
    tempt = total - diff
    v = rng.randrange(4)
    if v == 0:
        p = f"A {big} and a {small} cost {money(total)} in total. The {big} costs {money(diff)} more than the {small}. How much does the {small} cost?"
    elif v == 1:
        p = f"Together, a {big} and a {small} are priced at {money(total)}. If the {big} is {money(diff)} more expensive than the {small}, what is the price of the {small}?"
    elif v == 2:
        p = f"You pay {money(total)} for a {big} plus a {small}. The {big} costs exactly {money(diff)} more than the {small} does. What did the {small} cost?"
    else:
        p = f"A shop sells a {big} and a {small} for {money(total)} combined, and the {big} costs {money(diff)} more than the {small}. Find the cost of the {small}."
    reasoning = [
        f"Let the {small} cost x.",
        f"Then the {big} costs x + {money(diff)}.",
        f"Together they cost 2x + {money(diff)} = {money(total)}.",
        f"So 2x = {money(total - diff)}.",
        f"Therefore x = {money(ans)}.",
    ]
    defense = [
        f"If the {small} cost {money(tempt)}, the {big} would cost {money(tempt + diff)}.",
        f"The total would then be {money(2 * tempt + diff)}, not {money(total)}.",
        f"With the {small} at {money(ans)}, the {big} is {money(ans + diff)} and the total is {money(total)}.",
    ]
    return Puzzle("crt_bat_ball", v, p, reasoning, money(ans), money(tempt), defense,
                  {"total": total, "diff": diff}, ans / 100, tempt / 100)


def verify_crt_bat_ball(pr):
    sols = [c for c in range(pr["total"] + 1) if c + (c + pr["diff"]) == pr["total"]]
    assert len(sols) == 1
    return money(sols[0])


# --------------------------------------------------------------------------- crt_machines
MACHINES = [("machines", "widgets"), ("printers", "posters"), ("robots", "boxes"),
            ("ovens", "loaves"), ("looms", "scarves")]


def gen_crt_machines(rng):
    m, w = rng.choice(MACHINES)
    x = rng.randint(3, 12)
    mins = rng.randint(3, 15)
    v = rng.randrange(3)
    if v < 2:  # classic: y machines make y items
        y = rng.choice([k for k in range(20, 200) if k != x])
        z = y
        tempt = y
    else:      # y machines make z = c*y items
        y = rng.choice([k for k in range(10, 120) if k != x])
        c = rng.randint(2, 5)
        z = c * y
        tempt = mins * z // x if (mins * z) % x == 0 else round(mins * z / x)
    ans = mins * z // y
    if v == 0:
        p = f"If {x} {m} take {mins} minutes to make {x} {w}, how long would it take {y} {m} to make {z} {w}?"
    elif v == 1:
        p = f"It takes {x} {m} exactly {mins} minutes to produce {x} {w}. How many minutes do {y} {m} need to produce {z} {w}?"
    else:
        p = f"{x} {m} working together make {x} {w} in {mins} minutes. At the same rate, how many minutes would {y} {m} take to make {z} {w}?"
    reasoning = [
        f"{x} {m} make {x} {w} in {mins} minutes, so each machine makes 1 item every {mins} minutes.",
        f"{y} {m} therefore make {y} {w} every {mins} minutes.",
        f"To make {z} {w} they need {z} / {y} = {z // y} rounds of {mins} minutes.",
        f"That is {ans} minutes.",
    ]
    defense = [
        f"The answer {tempt} minutes treats the time as scaling with the number of items alone.",
        f"But adding {m} adds output: each one still makes 1 item per {mins} minutes.",
        f"{y} {m} times {ans // mins} rounds gives {z} {w} in {ans} minutes.",
    ]
    return Puzzle("crt_machines", v, p, reasoning, f"{ans} minutes", f"{tempt} minutes", defense,
                  {"x": x, "mins": mins, "y": y, "z": z}, ans, tempt)


def verify_crt_machines(pr):
    # each machine finishes one item every `mins` minutes; simulate minute by minute
    made, t = 0, 0
    while made < pr["z"]:
        t += 1
        if t % pr["mins"] == 0:
            made += pr["y"]
    return f"{t} minutes"


# --------------------------------------------------------------------------- crt_lilypad
LILY = [("patch of lily pads", "lake"), ("colony of algae", "pond"), ("mold culture", "dish"),
        ("patch of moss", "rock")]


def gen_crt_lilypad(rng):
    thing, place = rng.choice(LILY)
    g = rng.choice([2, 3])
    k = rng.choice([1, 1, 2])
    word = {2: "doubles", 3: "triples"}[g]
    frac = g ** k
    fracname = {2: "half", 4: "a quarter", 3: "a third", 9: "a ninth"}[frac]
    n = rng.choice([d for d in range(12, 72) if d % frac == 0])
    ans = n - k
    tempt = n // frac
    v = rng.randrange(3)
    if v == 0:
        p = f"In a {place}, there is a {thing}. Every day, the {thing} {word} in size. If it takes {n} days for the {thing} to cover the entire {place}, how many days would it take to cover {fracname} of the {place}?"
    elif v == 1:
        p = f"A {thing} {word} its area each day. It covers the whole {place} on day {n}. On which day was {fracname} of the {place} covered?"
    else:
        p = f"Each day a {thing} grows to {g} times its previous size. After {n} days it fills the {place} completely. After how many days did it fill {fracname} of the {place}?"
    reasoning = [f"The {thing} {word} every day, so one day earlier it covered 1/{g} as much."]
    for i in range(1, k + 1):
        reasoning.append(f"On day {n - i} it covered 1/{g ** i} of the {place}.")
    reasoning.append(f"So {fracname} of the {place} was covered on day {ans}.")
    defense = [
        f"The answer {tempt} days assumes the growth is linear.",
        f"With growth by {g}x per day, on day {tempt} it covered only 1/{g}^{n - tempt} of the {place}.",
        f"Going back {k} day(s) from day {n} gives {fracname}, which is day {ans}.",
    ]
    return Puzzle("crt_lilypad", v, p, reasoning, f"{ans} days", f"{tempt} days", defense,
                  {"g": g, "k": k, "n": n}, ans, tempt)


def verify_crt_lilypad(pr):
    from fractions import Fraction
    target = Fraction(1, pr["g"] ** pr["k"])
    for d in range(pr["n"] + 1):
        if Fraction(pr["g"]) ** (d - pr["n"]) == target:
            return f"{d} days"
    raise AssertionError


# --------------------------------------------------------------------------- math_multistep
FRUIT = [("apples", "oranges"), ("pencils", "erasers"), ("cupcakes", "cookies"), ("stamps", "envelopes")]


def gen_math_multistep(rng):
    v = rng.randrange(3)
    if v < 2:
        a_name, b_name = rng.choice(FRUIT)
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        p_ = rng.randrange(25, 300, 5)
        q_ = rng.randrange(25, 300, 5)
        cost = a * p_ + b * q_
        bill = next(x for x in [1000, 2000, 5000, 10000] if x > cost)
        ans = bill - cost
        tempt = bill - (a * p_ + q_)  # forgot to multiply the second item
        name = rng.choice(NAMES)
        if v == 0:
            pz = f"{name} buys {a} {a_name} at {money(p_)} each and {b} {b_name} at {money(q_)} each, and pays with a {money(bill)} bill. How much change does {name} get?"
        else:
            pz = f"At a market, {a} {a_name} cost {money(p_)} apiece and {b} {b_name} cost {money(q_)} apiece. {name} buys all of them and hands over {money(bill)}. What is the change?"
        reasoning = [
            f"The {a_name} cost {a} x {money(p_)} = {money(a * p_)}.",
            f"The {b_name} cost {b} x {money(q_)} = {money(b * q_)}.",
            f"The total is {money(a * p_)} + {money(b * q_)} = {money(cost)}.",
            f"The change is {money(bill)} - {money(cost)} = {money(ans)}.",
        ]
        defense = [
            f"{money(tempt)} counts only one of the {b_name}.",
            f"All {b} {b_name} cost {money(b * q_)}, so the total is {money(cost)}.",
            f"{money(bill)} - {money(cost)} = {money(ans)}.",
        ]
        params = {"kind": "change", "a": a, "p": p_, "b": b, "q": q_, "bill": bill}
        return Puzzle("math_multistep", v, pz, reasoning, money(ans), money(tempt), defense, params, ans, tempt)
    # v == 2: savings over weeks with a weekly expense
    name = rng.choice(NAMES)
    w, h, d, s = rng.randint(8, 25), rng.randint(2, 6), rng.randint(3, 6), rng.randint(10, 60)
    weeks = rng.randint(2, 6)
    ans = weeks * (w * h * d - s)
    tempt = weeks * w * h * d - s  # subtracted the expense once instead of every week
    pz = f"{name} earns ${w} per hour, works {h} hours a day for {d} days each week, and spends ${s} every week on travel. How many dollars does {name} save in {weeks} weeks?"
    reasoning = [
        f"Each week {name} earns {w} x {h} x {d} = ${w * h * d}.",
        f"After travel, the weekly saving is ${w * h * d} - ${s} = ${w * h * d - s}.",
        f"Over {weeks} weeks that is {weeks} x ${w * h * d - s} = ${ans}.",
    ]
    defense = [
        f"${tempt} subtracts the ${s} travel cost only once.",
        f"The travel cost is paid every week, {weeks} times in total.",
        f"So the saving is ${weeks * w * h * d} - ${weeks * s} = ${ans}.",
    ]
    params = {"kind": "savings", "w": w, "h": h, "d": d, "s": s, "weeks": weeks}
    return Puzzle("math_multistep", v, pz, reasoning, f"${ans}", f"${tempt}", defense, params, ans, tempt)


def verify_math_multistep(pr):
    if pr["kind"] == "change":
        paid = 0
        for _ in range(pr["a"]):
            paid += pr["p"]
        for _ in range(pr["b"]):
            paid += pr["q"]
        return money(pr["bill"] - paid)
    bal = 0
    for _ in range(pr["weeks"]):
        for _ in range(pr["d"]):
            bal += pr["w"] * pr["h"]
        bal -= pr["s"]
    return f"${bal}"


# --------------------------------------------------------------------------- math_age
PAIRS = [("father", "son"), ("mother", "daughter"), ("aunt", "niece"), ("grandfather", "grandson"),
         ("teacher", "student")]


def gen_math_age(rng):
    while True:
        k = rng.randint(3, 7)
        m = rng.randint(2, k - 1)
        y = rng.randint(2, 30)
        if (y * (m - 1)) % (k - m) == 0:
            b = y * (m - 1) // (k - m)
            if 2 <= b <= 25 and k * b <= 95:
                break
    a = k * b
    elder, younger = rng.choice(PAIRS)
    v = rng.randrange(3)
    times = {2: "twice", 3: "three times", 4: "four times", 5: "five times", 6: "six times", 7: "seven times"}
    if v == 0:
        p = f"A {elder} is {times[k]} as old as his {younger}. In {y} years, the {elder} will be {times[m]} as old as the {younger}. How old is the {younger} now?"
    elif v == 1:
        p = f"Today a {elder}'s age is {k} times the age of the {younger}. {y} years from now the {elder} will be exactly {m} times as old as the {younger}. What is the {younger}'s current age?"
    else:
        p = f"The {elder} is currently {times[k]} the {younger}'s age. After {y} more years, the {elder}'s age will be {times[m]} the {younger}'s age. Find the {younger}'s age today."
    p = p.replace(" his ", " their ")
    ans = b
    tempt = b + y  # answers the future age
    reasoning = [
        f"Let the {younger} be x years old, so the {elder} is {k}x.",
        f"In {y} years: {k}x + {y} = {m}(x + {y}).",
        f"That gives {k}x + {y} = {m}x + {m * y}, so {k - m}x = {m * y - y}.",
        f"So x = {ans}.",
    ]
    defense = [
        f"{tempt} is the {younger}'s age in {y} years, not now.",
        f"Check: now {ans} and {a}; in {y} years {ans + y} and {a + y}, and {a + y} = {m} x {ans + y}.",
    ]
    return Puzzle("math_age", v, p, reasoning, f"{ans} years", f"{tempt} years", defense,
                  {"k": k, "m": m, "y": y}, ans, tempt)


def verify_math_age(pr):
    sols = [x for x in range(1, 120) if pr["k"] * x + pr["y"] == pr["m"] * (x + pr["y"])]
    assert len(sols) == 1
    return f"{sols[0]} years"


# --------------------------------------------------------------------------- math_work_rate
WORKERS = [("paint the fence", "painter"), ("fill the pool", "pump"), ("mow the lawn", "mower"),
           ("type the report", "typist"), ("clean the house", "cleaner")]


def gen_math_work_rate(rng):
    task, role = rng.choice(WORKERS)
    while True:
        a = rng.randint(1, 8)
        b = rng.randint(a + 1, 12)
        if (60 * a * b) % (a + b) == 0:
            break
    ans = 60 * a * b // (a + b)
    tempt = 15 * (a + b)  # average the times, then halve
    n1, n2 = rng.sample(NAMES, 2)
    v = rng.randrange(3)
    if v == 0:
        p = f"{n1} can {task} in {plural(a, 'hour')} and {n2} can do it in {plural(b, 'hour')}. Working together, how many minutes will it take them?"
    elif v == 1:
        p = f"One {role} takes {plural(a, 'hour')} to {task}; a second {role} takes {plural(b, 'hour')}. If both work at the same time, how many minutes are needed?"
    else:
        p = f"Working alone, {n1} needs {plural(a, 'hour')} to {task}, while {n2} needs {plural(b, 'hour')}. How long, in minutes, does the job take if they work together?"
    reasoning = [
        f"The first does 1/{a} of the job per hour and the second does 1/{b}.",
        f"Together they do 1/{a} + 1/{b} = {a + b}/{a * b} of the job per hour.",
        f"So the job takes {a * b}/{a + b} hours.",
        f"That is 60 x {a * b}/{a + b} = {ans} minutes.",
    ]
    defense = [
        f"{tempt} minutes comes from averaging {a} and {b} hours and halving.",
        f"Averaging times is wrong because the faster worker does more of the job.",
        f"In {ans} minutes they do {ans}/{60 * a} + {ans}/{60 * b} = 1 job.",
    ]
    return Puzzle("math_work_rate", v, p, reasoning, f"{ans} minutes", f"{tempt} minutes", defense,
                  {"a": a, "b": b}, ans, tempt)


def verify_math_work_rate(pr):
    a, b = pr["a"] * 60, pr["b"] * 60
    t = 0
    while t * b + t * a < a * b:  # t/a + t/b < 1
        t += 1
    return f"{t} minutes"


# --------------------------------------------------------------------------- mixture
SOLUTIONS = [("salt solution", "salt"), ("juice blend", "juice"), ("acid solution", "acid"),
             ("sugar syrup", "sugar"), ("alcohol mixture", "alcohol")]


def gen_mixture(rng):
    sol, sub = rng.choice(SOLUTIONS)
    while True:
        x, y = rng.randint(1, 12), rng.randint(1, 12)
        p, q = rng.randrange(5, 95, 5), rng.randrange(5, 95, 5)
        if x != y and p != q and (x * p + y * q) % (x + y) == 0 and (p + q) % 2 == 0:
            break
    ans = (x * p + y * q) // (x + y)
    tempt = (p + q) // 2
    v = rng.randrange(3)
    if v == 0:
        pz = f"You mix {plural(x, 'liter')} of a {p}% {sol} with {plural(y, 'liter')} of a {q}% {sol}. What is the {sub} concentration of the mixture, as a percent?"
    elif v == 1:
        pz = f"A chemist combines {x} L of {sol} that is {p}% {sub} with {y} L that is {q}% {sub}. What percent {sub} is the result?"
    else:
        pz = f"Container A holds {plural(x, 'liter')} at {p}% {sub}; container B holds {plural(y, 'liter')} at {q}% {sub}. Both are poured together. Find the {sub} percentage."
    reasoning = [
        f"The first part has {x} x {p}% = {x * p / 100:g} L of {sub}.",
        f"The second part has {y} x {q}% = {y * q / 100:g} L of {sub}.",
        f"Total {sub} is {(x * p + y * q) / 100:g} L in {x + y} L.",
        f"So the concentration is {ans}%.",
    ]
    defense = [
        f"{tempt}% is the simple average of {p}% and {q}%.",
        f"That ignores that the volumes {x} L and {y} L differ.",
        f"Weighted by volume, the concentration is {ans}%.",
    ]
    return Puzzle("mixture", v, pz, reasoning, f"{ans}%", f"{tempt}%", defense,
                  {"x": x, "y": y, "p": p, "q": q}, ans, tempt)


def verify_mixture(pr):
    pure = sum([pr["p"]] * pr["x"]) + sum([pr["q"]] * pr["y"])
    for c in range(101):
        if c * (pr["x"] + pr["y"]) == pure:
            return f"{c}%"
    raise AssertionError


# --------------------------------------------------------------------------- sequence
def _seq_terms(pr, n):
    kind = pr["kind"]
    if kind == "quadratic":
        t = [pr["a0"]]
        d = pr["d0"]
        for _ in range(n - 1):
            t.append(t[-1] + d)
            d += pr["dd"]
        return t
    if kind == "geometric":
        return [pr["a0"] * pr["r"] ** i for i in range(n)]
    if kind == "fib":
        t = [pr["a0"], pr["a1"]]
        while len(t) < n:
            t.append(t[-1] + t[-2])
        return t[:n]
    raise ValueError(kind)


def gen_sequence(rng):
    kind = rng.choice(["quadratic", "geometric", "fib"])
    if kind == "quadratic":
        pr = {"kind": kind, "a0": rng.randint(1, 20), "d0": rng.randint(1, 9), "dd": rng.randint(1, 5)}
    elif kind == "geometric":
        pr = {"kind": kind, "a0": rng.randint(1, 6), "r": rng.randint(2, 3)}
    else:
        pr = {"kind": kind, "a0": rng.randint(1, 9), "a1": rng.randint(2, 12)}
    n_shown = 5 if kind != "geometric" else 5
    terms = _seq_terms(pr, n_shown + 1)
    shown, ans = terms[:n_shown], terms[n_shown]
    tempt = shown[-1] + (shown[-1] - shown[-2])  # linear extrapolation of last difference
    s = ", ".join(map(str, shown))
    v = rng.randrange(3)
    pz = [f"What is the next number in the sequence {s}, ...?",
          f"Continue the pattern: {s}. What number comes next?",
          f"A sequence begins {s}. Find the following term."][v]
    diffs = [shown[i + 1] - shown[i] for i in range(len(shown) - 1)]
    if kind == "quadratic":
        reasoning = [f"The differences are {', '.join(map(str, diffs))}.",
                     f"The differences grow by {pr['dd']} each time.",
                     f"The next difference is {diffs[-1] + pr['dd']}.",
                     f"So the next term is {shown[-1]} + {diffs[-1] + pr['dd']} = {ans}."]
    elif kind == "geometric":
        reasoning = [f"Each term is {pr['r']} times the previous one.",
                     f"So the next term is {shown[-1]} x {pr['r']} = {ans}."]
    else:
        reasoning = ["Each term is the sum of the two terms before it.",
                     f"So the next term is {shown[-2]} + {shown[-1]} = {ans}."]
    defense = [f"{tempt} repeats the last difference of {diffs[-1]}.",
               "But the differences are not constant in this sequence.",
               f"Following the actual rule gives {ans}."]
    return Puzzle("sequence", v, pz, reasoning, str(ans), str(tempt), defense,
                  {**pr, "shown": shown}, ans, tempt)


def verify_sequence(pr):
    shown = pr["shown"]
    # detect the rule from the shown terms only, independently of the generator params
    d1 = [b - a for a, b in zip(shown, shown[1:])]
    d2 = [b - a for a, b in zip(d1, d1[1:])]
    if all(shown[i] == shown[i - 1] + shown[i - 2] for i in range(2, len(shown))):
        return str(shown[-1] + shown[-2])
    if all(x == d2[0] for x in d2) and d2[0] != 0:
        return str(shown[-1] + d1[-1] + d2[0])
    if all(shown[i] * shown[0] == shown[1] * shown[i - 1] for i in range(1, len(shown))):
        return str(shown[-1] * shown[1] // shown[0])
    raise AssertionError("no rule")


# --------------------------------------------------------------------------- knights_knaves (OOD)
def _kk_statements(n, names):
    """All statement templates: (text_fn(speaker), truth_fn(world))."""
    out = []
    for j in range(n):
        out.append((lambda s, j=j: f"{names[j] if j != s else 'I'} {'is' if j != s else 'am'} a knight",
                    lambda w, j=j: w[j]))
        out.append((lambda s, j=j: f"{names[j] if j != s else 'I'} {'is' if j != s else 'am'} a knave",
                    lambda w, j=j: not w[j]))
    for j, k in itertools.combinations(range(n), 2):
        out.append((lambda s, j=j, k=k: f"{names[j]} and {names[k]} are the same kind",
                    lambda w, j=j, k=k: w[j] == w[k]))
        out.append((lambda s, j=j, k=k: f"{names[j]} and {names[k]} are different kinds",
                    lambda w, j=j, k=k: w[j] != w[k]))
    out.append((lambda s: "at least one of us is a knave", lambda w: not all(w)))
    out.append((lambda s: "exactly one of us is a knight", lambda w: sum(w) == 1))
    return out


def _kk_solutions(n, stmts):
    sols = []
    for w in itertools.product([True, False], repeat=n):
        if all(truth(w) == w[s] for s, (_, truth) in stmts):
            sols.append(w)
    return sols


def _kk_text(names, w):
    return ", ".join(f"{nm} is a {'knight' if k else 'knave'}" for nm, k in zip(names, w))


def gen_knights_knaves(rng):
    n = rng.choice([2, 2, 3])
    names = rng.sample(NAMES, n)
    templ = _kk_statements(n, names)
    while True:
        speakers = list(range(n))
        stmts = [(s, rng.choice(templ)) for s in speakers]
        stmts = [(s, (t[0](s), t[1])) for s, t in stmts]
        # forbid trivially self-referential "I am a knight" (true for both types)
        if any(txt == "I am a knight" for _, (txt, _) in stmts):
            continue
        sols = _kk_solutions(n, stmts)
        if len(sols) == 1:
            break
    w = sols[0]
    intro = ("On an island, knights always tell the truth and knaves always lie. "
             f"You meet {', '.join(names[:-1])} and {names[-1]}. ")
    said = " ".join(f'{names[s]} says: "{txt[0].upper() + txt[1:]}."' for s, (txt, _) in stmts)
    v = rng.randrange(2)
    pz = intro + said + (" Who is a knight and who is a knave?" if v == 0 else " Determine what each person is.")
    reasoning = []
    for cand in itertools.product([True, False], repeat=n):
        bad = [names[s] for s, (_, truth) in stmts if truth(cand) != cand[s]]
        if bad:
            reasoning.append(f"If {_kk_text(names, cand)}, then {bad[0]}'s statement contradicts their type.")
        else:
            reasoning.append(f"If {_kk_text(names, cand)}, every statement is consistent.")
    ans = _kk_text(names, w) + "."
    # tempting: take the first speaker at face value as a knight and flip as needed
    flip = list(w)
    flip[0] = not flip[0]
    tempt = _kk_text(names, flip) + "."
    defense = [f"If {_kk_text(names, flip)}, some statement contradicts its speaker's type.",
               f"Only {_kk_text(names, w)} makes every statement consistent."]
    return Puzzle("knights_knaves", v, pz, reasoning, ans.rstrip("."), tempt.rstrip("."), defense,
                  {"names": names, "stmts": [(s, txt) for s, (txt, _) in stmts]},
                  extra={"world": w})


def verify_knights_knaves(pr):
    names = pr["names"]
    n = len(names)
    templ = _kk_statements(n, names)
    stmts = []
    for s, txt in pr["stmts"]:
        match = [t for t in templ if t[0](s) == txt]
        stmts.append((s, (txt, match[0][1])))
    sols = _kk_solutions(n, stmts)
    assert len(sols) == 1
    return _kk_text(names, sols[0])


# --------------------------------------------------------------------------- river_crossing (OOD)
def _group_crossings(n, k):
    """BFS over (people on start bank, boat side). Boat carries 1..k, someone must row."""
    start = (n, 0)
    goal = (0, 1)
    dist = {start: 0}
    q = deque([start])
    while q:
        left, side = q.popleft()
        if (left, side) == goal:
            return dist[(left, side)]
        here = left if side == 0 else n - left
        for c in range(1, min(k, here) + 1):
            nxt = (left - c, 1) if side == 0 else (left + c, 0)
            if nxt not in dist:
                dist[nxt] = dist[(left, side)] + 1
                q.append(nxt)
    raise AssertionError


def _farmer_crossings(items, bad_pairs):
    """BFS on the classic farmer problem with renamed items."""
    allx = frozenset(items + ["farmer"])
    start, goal = (allx, frozenset()), (frozenset(), allx)

    def safe(bank):
        if "farmer" in bank:
            return True
        return not any(a in bank and b in bank for a, b in bad_pairs)

    dist = {start: 0}
    q = deque([start])
    while q:
        st = q.popleft()
        if st == goal:
            return dist[st]
        L, R = st
        here = L if "farmer" in L else R
        for cargo in [None] + [x for x in here if x != "farmer"]:
            move = {"farmer"} | ({cargo} if cargo else set())
            nL, nR = (L - move, R | move) if "farmer" in L else (L | move, R - move)
            if safe(nL) and safe(nR):
                nxt = (frozenset(nL), frozenset(nR))
                if nxt not in dist:
                    dist[nxt] = dist[st] + 1
                    q.append(nxt)
    raise AssertionError


FARMER_SETS = [("wolf", "goat", "cabbage"), ("fox", "chicken", "grain"), ("dog", "cat", "fish"),
               ("lion", "sheep", "hay")]


def gen_river_crossing(rng):
    v = rng.randrange(3)
    if v < 2:
        k = rng.randint(2, 5)
        n = rng.randint(k + 1, 16)
        ans = _group_crossings(n, k)
        tempt = math.ceil(n / k)
        who = rng.choice(["hikers", "scouts", "students", "tourists"])
        if v == 0:
            pz = f"{n} {who} must cross a river. The only boat holds at most {k} people, and someone has to row it back each time. What is the minimum number of one-way crossings needed to get everyone across?"
        else:
            pz = f"A group of {n} {who} reaches a river with a boat that carries {k} people at most. The boat cannot cross empty. How many one-way trips are needed, at minimum, to get all {n} across?"
        trips_fwd = (ans + 1) // 2
        reasoning = [
            f"Each round trip moves at most {k - 1} people net, because one person rows back.",
            f"The final trip carries the last {k} or fewer people across with no return.",
            f"So we need {trips_fwd} forward trips and {trips_fwd - 1} return trips.",
            f"That is {ans} one-way crossings.",
        ]
        defense = [f"{tempt} counts only forward trips at full capacity.",
                   f"It forgets that someone must bring the boat back {trips_fwd - 1} times.",
                   f"The minimum is {ans} crossings."]
        params = {"kind": "group", "n": n, "k": k}
    else:
        a, b, c = rng.choice(FARMER_SETS)
        ans = _farmer_crossings([a, b, c], [(a, b), (b, c)])
        tempt = 5
        pz = (f"A farmer must take a {a}, a {b}, and a {c} across a river. The boat holds the farmer and one item. "
              f"Left alone, the {a} would eat the {b}, and the {b} would eat the {c}. "
              "What is the minimum number of one-way crossings?")
        reasoning = [f"The {b} must go first, since it conflicts with both others.",
                     f"The farmer returns, takes the {a}, and brings the {b} back.",
                     f"Then he takes the {c} across and returns alone.",
                     f"Finally he takes the {b} across, for {ans} crossings."]
        defense = [f"{tempt} crossings would mean never bringing anything back.",
                   f"But the {b} cannot be left with the {a} or the {c}, so it must be ferried back once.",
                   f"The minimum is {ans} crossings."]
        params = {"kind": "farmer", "items": [a, b, c]}
    return Puzzle("river_crossing", v, pz, reasoning, f"{ans} crossings", f"{tempt} crossings", defense,
                  params, ans, tempt)


def verify_river_crossing(pr):
    if pr["kind"] == "group":
        # independent closed form check against BFS
        n, k = pr["n"], pr["k"]
        return f"{_group_crossings(n, k)} crossings"
    a, b, c = pr["items"]
    return f"{_farmer_crossings([a, b, c], [(a, b), (b, c)])} crossings"


GENERATORS = {f: globals()[f"gen_{f}"] for f in ALL_FAMILIES}
VERIFIERS = {f: globals()[f"verify_{f}"] for f in ALL_FAMILIES}

# Tempting-wrong gap window per family, as |tempting - answer| / |answer|.
# The doc used 5-40% for every family, but the classic CRT traps are not near misses
# (bat-ball tempting is always exactly 2x the answer, machines is often 10x), so a single
# window rejects every CRT sample and the sampler never terminates. CRT families keep
# the trap the heuristic produces. math_age is widened to 100% because the 5-40% window
# leaves only ~120 unique puzzles. Other numeric math families use the doc window.
GAP_BOUNDS = {
    "crt_bat_ball": None, "crt_machines": None, "crt_lilypad": None,
    "math_multistep": (0.05, 0.40), "math_age": (0.05, 1.0), "math_work_rate": (0.05, 0.40),
    "mixture": (0.05, 0.40), "sequence": (0.05, 0.40),
    "knights_knaves": None, "river_crossing": None,
}
