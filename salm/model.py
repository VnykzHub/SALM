"""SALM model: signal tokenizer + signal encoder + causal byte decoder with cross-attention.

Changes from the design doc (each fixes a bug that crashed or silently broke training):
  * word2vec payload is 64-d; the doc added it straight to a d=512 vector. Now projected.
  * n_fam was 4 but there are 8 train families; proba vectors are len(TRAIN_FAMILIES).
  * LABEL vocab missed most family names (they all hashed to "__other").
  * pause_emb had 6 rows while pause_idx kept counting across turns (5+3=8 -> IndexError).
    Pause ids now restart per reasoning segment and the table size is max_pause.
  * The decoder had no positional encoding at all. Learned positions added.
  * A row with zero signal tokens crashed torch.cat; every row now has a [SIG] CLS token,
    which is also what the bytes-only baseline (run A) attends to.
  * nn.TransformerDecoder does not expose cross-attention weights, which the H5 audit
    needs, and norm_first left the output unnormalised (bad target for MSE alignment).
    Replaced with small pre-LN blocks + final LayerNorm and optional weight capture.
  * Token embeddings are a single vectorised lookup instead of a per-token python loop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data.families import ALL_FAMILIES, TRAIN_FAMILIES
from .signals import TECHNIQUES, W2V_DIM
from .tokens import N_BYTES, PAD

TECH_ID = {t: i for i, t in enumerate(TECHNIQUES)}
SIG_LABELS = ["number", "money", "time", "percent", "number_word", "person", "object", "role",
              *ALL_FAMILIES,
              # Tier-2 and Tier-3 families
              "gsm8k", "strategyqa", "crt_classic", "bbh_tracking", "bbh_logic",
              "calendar_reasoning", "clock_angles", "counting_combinatorics", "probability_simple",
              "unit_conversion_trap", "percent_change_trap",
              "__other"]
LABEL_ID = {l: i for i, l in enumerate(SIG_LABELS)}
CLS_TECH = len(TECHNIQUES)  # extra "technique" id for the always-present [SIG] token


def label_id(label):
    return LABEL_ID.get(label, LABEL_ID["__other"])


@dataclass
class SALMConfig:
    d: int = 512
    n_tok_layers: int = 8
    n_sig_layers: int = 2
    n_heads: int = 8
    n_fam: int = len(TRAIN_FAMILIES)  # set from the signal cache in train.py
    max_pause: int = 10
    max_len: int = 1536
    dropout: float = 0.1
    techniques: list = field(default_factory=lambda: list(TECHNIQUES))  # enabled signals

    def to_dict(self):
        return asdict(self)


class SignalTokenizer(nn.Module):
    """Turns one row's frozen signal payloads into k trainable d-dim tokens."""

    def __init__(self, d, n_fam):
        super().__init__()
        self.d = d
        self.tech_emb = nn.Embedding(len(TECHNIQUES) + 1, d)
        self.label_emb = nn.Embedding(len(SIG_LABELS), d)
        self.scalar = nn.Linear(1, d)
        self.pos_feats = nn.Embedding(4, d)  # which position feature a scalar is
        self.proba_proj = nn.Linear(n_fam, d)
        self.byte_emb = nn.Embedding(256, d)
        self.byte_cnn = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.span_pos = nn.Linear(2, d)
        self.w2v_proj = nn.Linear(W2V_DIM, d)

    def _enc_text(self, s, max_len=32):
        b = list(s.encode("utf-8"))[:max_len] or [32]
        x = self.byte_emb(torch.tensor(b, device=self.byte_emb.weight.device))  # [L, d]
        return self.byte_cnn(x.T[None]).amax(-1).squeeze(0)

    def forward(self, sig, name, text_len):
        dev = self.tech_emb.weight.device
        t = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt, device=dev)
        tid = self.tech_emb(t(TECH_ID[name], torch.long))
        if name in ("regex", "gliner"):
            if not sig:
                return torch.empty(0, self.d, device=dev)
            return torch.stack([
                tid + self.label_emb(t(label_id(s["label"]), torch.long)) + self._enc_text(s["value"])
                + self.span_pos(t([s["start"] / text_len, s["end"] / text_len]))
                for s in sig])
        if name in ("bow", "tfidf"):
            return torch.stack([tid + self.label_emb(t(label_id(sig["label"]), torch.long)),
                                tid + self.proba_proj(t(sig["proba"]))])
        if name == "fasttext":
            return torch.stack([tid + self.label_emb(t(label_id(sig["labels"][0]), torch.long)),
                                tid + self.proba_proj(t(sig["probs"]))])
        if name == "bm25":
            if not sig:
                return torch.empty(0, self.d, device=dev)
            return torch.stack([tid + self.label_emb(t(label_id(x["family"]), torch.long))
                                + self.scalar(t([x["score"]])) for x in sig])
        if name == "word2vec":
            v = t(sig["vec"])
            v = F.normalize(v, dim=-1) if v.norm() > 0 else v
            return (tid + self.w2v_proj(v)).unsqueeze(0)
        if name == "position":
            vals = [sig["cursor_pos"] / 256.0, sig["span_count"] / 10.0, sig["span_density"],
                    sig["n_numbers"] / 10.0]
            return torch.stack([tid + self.pos_feats.weight[i] + self.scalar(t([v])) for i, v in enumerate(vals)])
        raise KeyError(name)


class MHA(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.h, self.dh, self.dropout = h, d // h, dropout
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x, mem=None, key_pad=None, causal=False, need_weights=False):
        src = x if mem is None else mem
        B, T, D = x.shape
        S = src.size(1)
        q = self.q(x).view(B, T, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(src).view(B, S, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        mask = None if key_pad is None else ~key_pad[:, None, None, :]  # True = may attend
        w = None
        if need_weights:
            att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
            if causal:
                att = att.masked_fill(torch.triu(torch.ones(T, S, dtype=torch.bool, device=x.device), 1), float("-inf"))
            if mask is not None:
                att = att.masked_fill(~mask, float("-inf"))
            att = att.softmax(-1)
            w = att.mean(1)  # [B, T, S], averaged over heads
            out = att @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                                 dropout_p=self.dropout if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(B, T, D)), w


class Block(nn.Module):
    def __init__(self, d, h, dropout, cross=True):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), MHA(d, h, dropout)
        self.cross = cross
        if cross:
            self.ln2, self.xattn = nn.LayerNorm(d), MHA(d, h, dropout)
        self.ln3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x, mem=None, mem_pad=None, causal=True, self_pad=None, need_weights=False):
        a, _ = self.attn(self.ln1(x), key_pad=self_pad, causal=causal)
        x = x + a
        w = None
        if self.cross:
            c, w = self.xattn(self.ln2(x), mem, key_pad=mem_pad, need_weights=need_weights)
            x = x + c
        return x + self.mlp(self.ln3(x)), w


class SALM(nn.Module):
    def __init__(self, cfg: SALMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        # 256 byte ids + max_pause latent pause ids (input only; lm_head predicts bytes only)
        self.tok_emb = nn.Embedding(N_BYTES + cfg.max_pause, d)
        self.pos_emb = nn.Embedding(cfg.max_len, d)
        self.sig_tok = SignalTokenizer(d, cfg.n_fam)
        self.sig_enc = nn.ModuleList([Block(d, cfg.n_heads, cfg.dropout, cross=False) for _ in range(cfg.n_sig_layers)])
        self.sig_ln = nn.LayerNorm(d)
        self.dec = nn.ModuleList([Block(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_tok_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, N_BYTES)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    @property
    def device(self):
        return self.tok_emb.weight.device

    def signal_tokens(self, sig, text_len):
        """-> ([k, d] tokens, [k] technique id per token). Token 0 is always [SIG]."""
        cls = self.sig_tok.tech_emb.weight[CLS_TECH][None]
        toks, techs = [cls], [CLS_TECH]
        for name in TECHNIQUES:
            if name not in self.cfg.techniques or name not in sig:
                continue
            p = self.sig_tok(sig[name], name, max(text_len, 1))
            toks.append(p)
            techs += [TECH_ID[name]] * p.size(0)
        return torch.cat(toks, 0), techs

    def encode_signals(self, sigs_batch, text_lens):
        toks, techs = zip(*[self.signal_tokens(s, n) for s, n in zip(sigs_batch, text_lens)])
        L = max(t.size(0) for t in toks)
        B = len(toks)
        pad = torch.zeros(B, L, self.cfg.d, device=self.device)
        mask = torch.ones(B, L, dtype=torch.bool, device=self.device)  # True = padding
        for i, t in enumerate(toks):
            pad[i, : t.size(0)] = t
            mask[i, : t.size(0)] = False
        x = pad
        for blk in self.sig_enc:
            x, _ = blk(x, causal=False, self_pad=mask)
        return self.sig_ln(x), mask, list(techs)

    def forward(self, ids, sigs_batch, text_lens, need_weights=False):
        """ids: LongTensor [B, T] (bytes < 256, pauses >= 256, PAD-padded on the right).
        Returns logits [B, T, 256], final hidden h [B, T, d], and (optionally) cross-attn
        weights per layer [B, T, K] plus per-row technique ids of the K signal tokens."""
        sig_ctx, sig_mask, techs = self.encode_signals(sigs_batch, text_lens)
        B, T = ids.shape
        x = self.tok_emb(ids) + self.pos_emb(torch.arange(T, device=ids.device))[None]
        ws = []
        for blk in self.dec:
            x, w = blk(x, sig_ctx, sig_mask, causal=True, need_weights=need_weights)
            ws.append(w)
        h = self.ln_f(x)
        out = {"logits": self.lm_head(h), "h": h}
        if need_weights:
            out["cross_attn"] = ws
            out["sig_techs"] = techs
        return out


def collate(encoded, max_len, device):
    """encoded: list of (ids, train_mask, meta). Right-pads to the batch max (capped).
    Returns ids [B,T], target_mask [B,T] (True where ids[t] is a training target)."""
    T = min(max(len(e[0]) for e in encoded), max_len)
    ids = torch.full((len(encoded), T), PAD, dtype=torch.long)
    tmask = torch.zeros((len(encoded), T), dtype=torch.bool)
    for i, (s, m, _) in enumerate(encoded):
        s, m = s[:T], m[:T]
        ids[i, : len(s)] = torch.tensor(s)
        tmask[i, : len(m)] = torch.tensor(m)
    return ids.to(device), tmask.to(device)


def lm_loss(logits, ids, tmask):
    """Next-byte loss. Position t predicts ids[t+1]; only where ids[t+1] is a target
    (assistant bytes; never user text, PAD or pause tokens)."""
    tgt = ids[:, 1:]
    m = tmask[:, 1:] & (tgt < N_BYTES)
    return F.cross_entropy(logits[:, :-1][m].float(), tgt[m])


# --------------------------------------------------------------------------- cached decoding
def _heads(x, mha):
    B, T, D = x.shape
    return x.view(B, T, mha.h, mha.dh).transpose(1, 2)


@torch.no_grad()
def decode_prefill(model, ids, real, sigs_batch, text_lens):
    """KV-cached decoding, step 1. ids [B, L] LEFT-padded, real [B, L] True on real tokens.
    Returns (logits of the last position [B, 256], state). Rows keep their own positions
    (pads do not count), so results match the uncached right-padded forward."""
    sig_ctx, sig_mask, _ = model.encode_signals(sigs_batch, text_lens)
    B, L = ids.shape
    pos = (real.long().cumsum(1) - 1).clamp(min=0)
    x = model.tok_emb(ids) + model.pos_emb(pos)
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=ids.device))
    allow = causal[None] & real[:, None, :]                       # [B, L, L]
    allow = allow | torch.eye(L, dtype=torch.bool, device=ids.device)[None]  # pads attend to self
    cache = []
    for blk in model.dec:
        a = blk.attn
        h = blk.ln1(x)
        q = _heads(a.q(h), a)
        k, v = a.kv(h).chunk(2, dim=-1)
        k, v = _heads(k, a), _heads(v, a)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=allow[:, None])
        x = x + a.o(o.transpose(1, 2).reshape(B, L, -1))
        xa = blk.xattn
        mk, mv = xa.kv(sig_ctx).chunk(2, dim=-1)
        mk, mv = _heads(mk, xa), _heads(mv, xa)
        c = F.scaled_dot_product_attention(_heads(xa.q(blk.ln2(x)), xa), mk, mv,
                                           attn_mask=~sig_mask[:, None, None, :])
        x = x + xa.o(c.transpose(1, 2).reshape(B, L, -1))
        x = x + blk.mlp(blk.ln3(x))
        cache.append([k, v, mk, mv])
    logits = model.lm_head(model.ln_f(x[:, -1]))
    state = {"cache": cache, "real": real, "pos": pos[:, -1], "sig_mask": sig_mask}
    return logits, state


@torch.no_grad()
def decode_step(model, tok, state):
    """Feed one token per row (LongTensor [B]); returns logits [B, 256] and updates state."""
    B = tok.size(0)
    pos = state["pos"] + 1
    if int(pos.max()) >= model.cfg.max_len:
        raise ValueError("sequence exceeds max_len")
    x = (model.tok_emb(tok) + model.pos_emb(pos))[:, None]
    real = torch.cat([state["real"], torch.ones(B, 1, dtype=torch.bool, device=tok.device)], 1)
    for blk, c in zip(model.dec, state["cache"]):
        a = blk.attn
        h = blk.ln1(x)
        q = _heads(a.q(h), a)
        k, v = a.kv(h).chunk(2, dim=-1)
        c[0] = torch.cat([c[0], _heads(k, a)], 2)
        c[1] = torch.cat([c[1], _heads(v, a)], 2)
        o = F.scaled_dot_product_attention(q, c[0], c[1], attn_mask=real[:, None, None, :])
        x = x + a.o(o.transpose(1, 2).reshape(B, 1, -1))
        xa = blk.xattn
        cc = F.scaled_dot_product_attention(_heads(xa.q(blk.ln2(x)), xa), c[2], c[3],
                                            attn_mask=~state["sig_mask"][:, None, None, :])
        x = x + xa.o(cc.transpose(1, 2).reshape(B, 1, -1))
        x = x + blk.mlp(blk.ln3(x))
    state["real"], state["pos"] = real, pos
    return model.lm_head(model.ln_f(x[:, 0])), state
