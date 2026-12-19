"""Byte-level chat tokenization for phase 1 (explicit CoT) and phase 2 (latent pauses).

Vocabulary
  0..5     special tokens PAD, USER, ASST, REASON, ANS, END
  6..255   raw UTF-8 bytes (text never contains bytes 0..5 in practice)
  256..    pause tokens P_0..P_{max_pause-1}; input-only, never predicted

Every sequence is a flat list of ints, so phase-1 and phase-2 sequences share one
code path (the design doc mixed ints and ("b", x) tuples, which made every phase-2
byte look like a pause).

Layout of one assistant turn
  phase 1:  ASST REASON <reasoning bytes> ANS <answer bytes> END
  phase 2:  ASST REASON P_0 .. P_{K-1}    ANS <answer bytes> END
REASON and ANS appear in both phases, so the answer always follows the same marker.
"""
from __future__ import annotations

import re

import numpy as np

PAD, USER, ASST, REASON, ANS, END = 0, 1, 2, 3, 4, 5
N_BYTES = 256
PAUSE_BASE = 256
SPECIAL_NAMES = {PAD: "<pad>", USER: "<user>", ASST: "<asst>", REASON: "<reason>", ANS: "<ans>", END: "<end>"}


def pause_id(k: int) -> int:
    return PAUSE_BASE + k


def is_pause(tok: int) -> bool:
    return tok >= PAUSE_BASE


def text_bytes(s: str) -> list[int]:
    return list(s.encode("utf-8"))


_SENT_RE = re.compile(r"(?<=[.;!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split reasoning on '.', ';', '!', '?' followed by whitespace."""
    return [s for s in _SENT_RE.split(text.strip()) if s]


def group_chunks(n_items: int, k: int) -> list[tuple[int, int]]:
    """Group n_items sentences into at most k contiguous chunks -> [(first, last_exclusive)]."""
    if n_items == 0:
        return []
    if n_items <= k:
        return [(i, i + 1) for i in range(n_items)]
    bounds = np.array_split(np.arange(n_items), k)
    return [(int(b[0]), int(b[-1]) + 1) for b in bounds]


def encode(row: dict, mode: str = "phase1", n_pause: int = 6, max_turns: int | None = None):
    """Encode a chat row.

    Returns (ids, train_mask, meta)
      ids         list[int]
      train_mask  list[bool]  True where the token is a training target (assistant bytes,
                              never user text, never pause tokens)
      meta        phase1: {"reason_chunks": [[(start, end), ...] per reasoning segment]}
                          byte-position ranges of the sentence chunks used as teacher targets
                  phase2: {"pause_pos": [[pos, ...K] per reasoning segment]}
    """
    assert mode in ("phase1", "phase2")
    ids: list[int] = []
    mask: list[bool] = []
    reason_chunks: list[list[tuple[int, int]]] = []
    pause_pos: list[list[int]] = []

    def add(toks, trainable):
        ids.extend(toks)
        mask.extend([trainable] * len(toks))

    turns = row["turns"] if max_turns is None else row["turns"][:max_turns]
    for turn in turns:
        if turn["role"] == "user":
            add([USER] + text_bytes(turn["text"]) + [END], False)
            continue
        add([ASST], False)  # ASST is given (it follows END of the user turn)
        segs = turn["segments"]
        reasoning = [s for s in segs if s["type"] == "reasoning"]
        answer = [s for s in segs if s["type"] == "answer"]
        rtext = " ".join(s["text"] for s in reasoning)
        add([REASON], True)
        if mode == "phase1":
            sents = split_sentences(rtext)
            chunks, starts = [], []
            for i, s in enumerate(sents):
                if i > 0:
                    add(text_bytes(" "), True)
                starts.append((len(ids), len(ids) + len(s.encode("utf-8"))))
                add(text_bytes(s), True)
            for a, b in group_chunks(len(sents), n_pause):
                chunks.append((starts[a][0], starts[b - 1][1]))
            reason_chunks.append(chunks)
        else:
            pos = []
            for k in range(n_pause):
                pos.append(len(ids))
                add([pause_id(k)], False)
            pause_pos.append(pos)
        add([ANS], True)
        add(text_bytes(" ".join(s["text"] for s in answer)), True)
        add([END], True)

    meta = {"reason_chunks": reason_chunks} if mode == "phase1" else {"pause_pos": pause_pos}
    return ids, mask, meta


def prompt_ids(row: dict) -> list[int]:
    """First user turn + ASST: what the model sees before it answers at eval time."""
    ids, _, _ = encode({"turns": row["turns"][:1]}, "phase1")
    return ids + [ASST]


def decode(ids) -> str:
    out = []
    buf = bytearray()
    for t in ids:
        if t >= 6 and t < 256:
            buf.append(t)
            continue
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
            buf = bytearray()
        out.append(f"<p{t - PAUSE_BASE}>" if is_pause(t) else SPECIAL_NAMES.get(t, f"<{t}>"))
    if buf:
        out.append(buf.decode("utf-8", errors="replace"))
    return "".join(out)
