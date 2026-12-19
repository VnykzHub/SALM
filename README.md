# SALM: Signal-Attention Latent Reasoning LM (prototype)

Signals as context (8 cheap typed extractors, cross-attended by a byte decoder) composed
with latent reasoning (reasoning replaced by K `<pause>` tokens whose hidden states are
aligned to a phase-1 teacher). Plus a *signal writer* (phase-1 SALM as a verified data
generator).

## Layout
```
salm/tokens.py          byte chat encoding, phase 1 (CoT) and phase 2 (pauses)
salm/data/families.py   10 Tier-1 generators + independent brute-force verifiers
salm/data/build.py      sample+verify, chat wrap, dedup, family split -> data/*.jsonl
salm/signals.py         8 extractors fit on train split only; cache -> data/signals.pkl
salm/model.py           SignalTokenizer, signal encoder, decoder w/ cross-attn
salm/train.py           phase1_step, cache_teacher_hidden, phase2_step, runs A-E
salm/evaluate.py        greedy decode, exact/substring match, attention audit (H5)
salm/writer.py          signal writer: k samples, answer-match verify, self-distill
salm/llm.py             DeepSeek client: hard call cap, disk cache, dry run, .env key
salm/data/tier2.py      HF benchmarks (GSM8K, StrategyQA, BBH, K&K, classic CRT), 0 API calls
salm/data/merge.py      merge Tiers 1-3 into data_full/ (family split kept)
salm/data/tier3.py      novel seed puzzles via API, solver-executed + fresh-solve check
salm/summarize.py       runs/*/eval json -> runs/summary.md
kaggle/kernel/          Kaggle kernel (2x T4): one run queue per GPU, resumable
scripts/kaggle_prepare.py  builds the salm-code and salm-data Kaggle datasets
scripts/smoke_test.py   CPU end-to-end check (~3 min)
```

## Run
```bash
pip install -r requirements.txt
python -m salm.data.build --out data            # 2,200 rows, ~3 s
python -m salm.signals --data data              # all 8 signals, ~20 s on CPU
python scripts/smoke_test.py                    # CPU end-to-end

# GPU (2x T4): one run per GPU, e.g. CUDA_VISIBLE_DEVICES=0 / 1
python -m salm.train --run B --out runs/B                         # signals + CoT (teacher)
python -m salm.train --run C --out runs/C --teacher runs/B/phase1.pt   # latent, K=6
python -m salm.train --run D --out runs/D --teacher runs/B/phase1.pt   # latent, K=10
python -m salm.train --run A --out runs/A                         # bytes-only
python -m salm.train --run E:bm25 --out runs/E_bm25               # ablation, from scratch
python -m salm.evaluate --ckpt runs/B/phase1.pt --mode phase1
python -m salm.evaluate --ckpt runs/C/phase2.pt --mode phase2 --audit
python -m salm.writer --ckpt runs/B/phase1.pt --n-per-family 100 --k 5 --rounds 2
```
Presets: `full` (d=512, 8+2 layers, 42M params, the doc's config), `small` (6.6M), `tiny` (0.3M, CPU).
For a clean signal ablation, train E from scratch (no `--teacher`): with a teacher the
dropped technique's tokenizer weights are simply unused but the decoder was trained with it.

## Kaggle (2x T4)
Adapted from the KaggleOPS layout (code dataset + data dataset + script kernel).
```bash
python scripts/kaggle_prepare.py                 # merges tiers -> data_full, signals, kaggle/upload_{code,data}
kaggle datasets create -p kaggle/upload_code     # later: kaggle datasets version -p ... -m "msg"
kaggle datasets create -p kaggle/upload_data
kaggle kernels push -p kaggle/kernel
kaggle kernels output vinayakm01/salm-training -p kaggle/output
```
- The 42M model doesn't need DDP, so the two T4s run two queues at once:
  GPU 0 runs B, C and D, then their evals. GPU 1 runs A, the 8 E ablations, then evals.
  `runs/summary.md` collects the results.
- Every phase checkpoints each epoch (atomic write, optimizer included) and a rerun
  resumes or skips finished phases. If a session dies, attach the previous output as a
  dataset containing `runs/` and push again.
- No internet in the kernel: signals are precomputed locally and shipped in salm-data;
  BM25 is built in, so only torch/numpy/sklearn are needed at train time.
- Env overrides: `SALM_PRESET` (full|small|tiny), `SALM_EPOCHS`.
- Eval decodes in batches of 32 rows (causal attention lets right-padded rows share a
  forward pass), roughly 20x faster than one row at a time.

## Tier 2 (Hugging Face, no API)
```bash
pip install datasets
python -m salm.data.tier2 --out data/tier2.jsonl     # HF_TOKEN read from .env
```
Each source is loaded independently and the report lists any that failed. Rows without
benchmark reasoning (BBH) are `eval_only`. Public knights_knaves and BBH go to `ood`.

## API usage (DeepSeek), kept minimal
| need | source | API calls |
|---|---|---|
| in-distribution reasoning | Tier-1 templates + signal writer | 0 |
| OOD val reasoning | Tier-1 programmatic knights_knaves / river_crossing | 0 |
| novel puzzle structures (100 seeds) | `salm.data.tier3` | ~400 expected, hard cap 400 |

```bash
cp .env.example .env        # put DEEPSEEK_API_KEY=... in .env (git-ignored)
python -m salm.data.tier3 --plan       # estimate, no network
python -m salm.data.tier3 --dry-run    # walk the pipeline against the cache, no network
python -m salm.data.tier3 --run --n-accept 100 --max-calls 400
```
Every response is cached in `api_cache/` (re-runs cost 0 calls), and `api_cache/ledger.json`
counts real calls across runs; the run stops at the cap. `--n-accept 50` roughly halves it.

## Data
With Tier 2 and 3 present, `python -m salm.data.merge` writes `data_full/`: Tier-2 gsm8k
and strategyqa plus the Tier-3 seed families join train (15% row holdout to test_in),
the 7 classic CRT items are test_in only, and public knights_knaves + BBH go to ood.
The family classifiers then cover every train family (n_fam is read from the signal cache).

Tier 1 alone:
| split | rows | families |
|---|---|---|
| train | 1,704 | 8 train families x 213 |
| test_in | 296 | same 8 families, held-out rows (15%) |
| ood | 200 | knights_knaves 100, river_crossing 100 (never trained on) |

Every row's answer is recomputed by an independent verifier (brute force / simulation /
BFS / rule detection from the shown terms) and rejected on mismatch.

## Changes from the design doc
Bugs that would have crashed or silently broken the experiment:
1. `encode_phase2` emitted `("b", x)` tuples but `forward` checked `isinstance(item, int)`,
   so every phase-2 byte was treated as a pause. One flat int vocab now: 0-255 bytes,
   256+ pauses.
2. `pause_emb` had 6 rows but `pause_idx` kept counting across turns (5+3 -> IndexError).
   Pause ids restart per segment; table size `max_pause` (10, for run D).
3. Teacher cache stored one mean per reasoning *segment*, while phase 2 matched pause j to
   cache row j (pause 2 of turn 1 aligned to turn 2). Now [segment][sentence-chunk] means;
   pause k of segment s aligns to chunk k of segment s; missing chunks masked.
4. Fixed K pauses per segment at train and test time (the model can't know the per-row
   sentence count at inference).
5. word2vec 64-d vector added to a 512-d embedding (shape error) -> projected.
6. `n_fam=4` with 8 train families; label vocab missed most family names.
7. No positional encoding in the decoder. Added learned positions.
8. Row with no signal tokens crashed `torch.cat`. Every row has a `[SIG]` token (also
   what bytes-only run A attends to).
9. `nn.TransformerDecoder` can't return cross-attention weights (needed for H5) and leaves
   outputs unnormalised (bad MSE target). Replaced with pre-LN blocks + final LayerNorm.
10. One 5-40% tempting-gap window for all families never terminates: bat-ball's trap is
    always exactly 2x. Gap window per family; CRT keeps its natural trap; math_age 5-100%.
11. Phase-1 ANS token only appeared after reasoning, phase-2 before the answer; now both
    phases use `REASON ... ANS answer END`.

Design choices:
- Loss on assistant tokens only (the doc also trained on predicting user text, including
  the colleague's wrong answer).
- Classifiers, Word2Vec, BM25 fit on the train split only; BM25 excludes self.
- Eval reports strict exact match on "The answer is: X." and the doc's substring match.
  Output length counts pause positions too.
- Audit reports total attention mass per technique and mass per token.
- fastText -> char n-gram + logistic regression; GLiNER -> rule-based tagger. Both have a
  hook for the real library (env flags in `signals.py`).

## Known caveats
- **Classifier leakage is total in-distribution**: BoW family accuracy is 100% on train and
  test_in, 0% on OOD (it can only name train families). The model can read the family label
  from signals in-distribution. OOD is the honest metric; consider an ablation without
  bow/tfidf/fasttext/bm25 labels.
- Tier-1 test_in rows share templates with train rows, so in-distribution scores mostly
  measure template fitting. OOD tests real transfer.
- Signal writer only covers families it was trained on (refuses others in code). Traces it
  generates for Tier-1 puzzles will be close to the templates, so augmentation adds volume
  more than diversity.
