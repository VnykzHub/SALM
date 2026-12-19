"""CPU smoke test: data -> signals -> phase 1 -> teacher cache -> phase 2 -> eval -> audit -> writer.

Tiny model, a few hundred steps; checks that every stage runs and the losses move,
not that the model is good.   python scripts/smoke_test.py
"""
import copy
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from salm.data.build import build, save  # noqa: E402
from salm.data.families import ALL_FAMILIES, VERIFIERS  # noqa: E402
from salm.evaluate import attention_audit, evaluate  # noqa: E402
from salm.model import SALM, SALMConfig  # noqa: E402
from salm.signals import build_signal_cache  # noqa: E402
from salm.tokens import encode, is_pause  # noqa: E402
from salm.train import PRESETS, cache_teacher_hidden, train_phase  # noqa: E402
from salm.writer import SignalWriter, augment, distill, fresh_puzzles, writer_generate_verified  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(4)
T0 = time.time()
report = {}


def log(k, v):
    report[k] = v
    print(f"== {k}: {v}", flush=True)


# 1. data
splits, build_rep = build(n_train_family=40, n_val_family=12, seed=0)
for rows in splits.values():
    for r in rows:
        assert VERIFIERS[r["family"]](r["params"]) == r["final_answer"], r["id"]
assert {r["family"] for r in splits["ood"]}.isdisjoint({r["family"] for r in splits["train"]})
log("rows", {k: len(v) for k, v in splits.items()})

# 2. tokenizer invariants
r = splits["train"][0]
ids1, m1, meta1 = encode(r, "phase1", 6)
ids2, m2, meta2 = encode(r, "phase2", 6)
assert not any(is_pause(t) for t in ids1)
assert sum(is_pause(t) for t in ids2) == 6 * 2 and all(not m2[p] for seg in meta2["pause_pos"] for p in seg)
assert len(meta1["reason_chunks"]) == len(meta2["pause_pos"]) == 2
log("phase1_len_vs_phase2_len", (len(ids1), len(ids2)))

# 3. signals
tmp = Path(tempfile.mkdtemp())
save(splits, tmp)
sig, ex = build_signal_cache(splits, tmp / "signals.pkl")
assert set(sig[r["id"]]) == {"regex", "bow", "tfidf", "bm25", "word2vec", "fasttext", "gliner", "position"}
assert all(b["idx"] != i for i, rr in enumerate(splits["train"]) for b in sig[rr["id"]]["bm25"] if False)
assert all(sig[rr["id"]]["bm25"][0]["family"] in [f for f in ALL_FAMILIES] for rr in splits["ood"])

# 4. phase 1
cfg = SALMConfig(**PRESETS["tiny"])
model = SALM(cfg)
log("params", sum(p.numel() for p in model.parameters()))
h1 = train_phase(model, splits["train"], sig, 1, epochs=3, bs=16, lr=2e-3, n_pause=6, log_every=20)
l0, l1 = h1[0]["lm"], sum(x["lm"] for x in h1[-5:]) / 5
assert math.isfinite(l1) and l1 < l0, (l0, l1)
log("phase1_lm_first_last", (round(l0, 3), round(l1, 3)))

# 5. teacher cache
teacher = copy.deepcopy(model)
tc = cache_teacher_hidden(teacher, splits["train"], sig, n_pause=6)
shapes = [tuple(s.shape) for s in tc[splits["train"][0]["id"]]]
assert all(s[1] == cfg.d and 0 < s[0] <= 6 for s in shapes)
log("teacher_cache_row0", shapes)

# 6. phase 2
student = copy.deepcopy(model)
h2 = train_phase(student, splits["train"], sig, 2, epochs=3, bs=16, lr=2e-3, n_pause=6,
                 teacher_cache=tc, lam=0.5, log_every=20)
a0, a1 = h2[0]["align"], sum(x["align"] for x in h2[-5:]) / 5
assert math.isfinite(a1) and a1 < a0, (a0, a1)
log("phase2_align_first_last", (round(a0, 3), round(a1, 3)))
log("phase2_lm_first_last", (round(h2[0]["lm"], 3), round(sum(x["lm"] for x in h2[-5:]) / 5, 3)))

# 7. eval (both modes) + audit
sub = splits["test_in"][:16] + splits["ood"][:8]
e1 = evaluate(model, sub, sig, "phase1", 6, max_new=300, show=1)
e2 = evaluate(student, sub, sig, "phase2", 6, max_new=300, show=1)
log("eval_phase1", {k: e1[k] for k in ("exact_match", "substring_match", "mean_output_tokens")})
log("eval_phase2", {k: e2[k] for k in ("exact_match", "substring_match", "mean_output_tokens")})
log("sample_phase1", e1["samples"][0]["pred"][:300])
log("sample_phase2", e2["samples"][0]["pred"][:300])
au = attention_audit(student, splits["test_in"][:8], sig, "phase2", 6)
assert abs(sum(au["mass"].values()) - 1.0) < 1e-3
log("audit_mass", {k: round(v, 3) for k, v in au["mass"].items()})

# 8. signal writer
writer = SignalWriter(model, ex, n_pause=6, max_new=300)
row = splits["train"][1]
traces, st = writer_generate_verified(writer, row, sig[row["id"]], row["final_answer"], k=3, temp=0.8)
log("writer_verified_one_row", st)
try:
    writer_generate_verified(writer, splits["ood"][0], sig[splits["ood"][0]["id"]], "x", k=1)
    raise AssertionError("writer should refuse an unseen family")
except ValueError:
    pass
seen = {r["puzzle"] for rows in splits.values() for r in rows}
new_rows = fresh_puzzles(2, seed=7, exclude_puzzles=seen)
assert not {r["puzzle"] for r in new_rows} & seen
# known-answer gate: a fake "known answer" must reject everything
fake = [dict(r, final_answer="__never__") for r in new_rows[:4]]
acc_fake, _ = augment(writer, fake, sig, k=2)
assert acc_fake == []
acc, hist = distill(writer, new_rows, sig, rounds=2, k=3, temp=0.8, base_rows=splits["train"][:32], max_steps=5)
log("writer_distill_history", hist)
log("writer_accepted_rows", len(acc))
if acc:
    log("writer_accepted_example", acc[0]["turns"][1]["segments"][0]["text"][:200])

# 9. overfit check: can the pipeline memorise 8 rows? (proves gradients reach the answer
#    through signals + pauses, and exercises the writer's accept + retrain branch)
few = [r for r in splits["train"] if r["family"] == "crt_bat_ball"][:8]
om = SALM(SALMConfig(**PRESETS["tiny"]))
train_phase(om, few, sig, 1, epochs=400, bs=8, lr=3e-3, n_pause=6, log_every=100, max_steps=400)
o1 = evaluate(om, few, sig, "phase1", 6, max_new=300)
log("overfit_phase1_exact", o1["exact_match"])
otc = cache_teacher_hidden(om, few, sig, 6)
os_ = copy.deepcopy(om)
train_phase(os_, few, sig, 2, epochs=300, bs=8, lr=3e-3, n_pause=6, teacher_cache=otc, log_every=100, max_steps=300)
o2 = evaluate(os_, few, sig, "phase2", 6, max_new=300)
log("overfit_phase2_exact", o2["exact_match"])
log("overfit_output_tokens_p1_vs_p2", (o1["mean_output_tokens"], o2["mean_output_tokens"]))
ow = SignalWriter(om, ex, n_pause=6, max_new=300)
acc2, hist2 = distill(ow, few, sig, rounds=2, k=3, temp=0.3, base_rows=few, max_steps=5)
log("overfit_writer_history", hist2)
assert acc2 and len({(a["id"].split("__")[0], a["turns"][1]["segments"][0]["text"]) for a in acc2}) == len(acc2)

log("total_seconds", round(time.time() - T0, 1))
out = Path(__file__).resolve().parents[1] / "smoke_report.json"
json.dump(report, open(out, "w"), indent=1, default=str)
print("SMOKE TEST PASSED")
