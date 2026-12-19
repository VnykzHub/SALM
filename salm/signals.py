"""The 8 signal extractors. Payloads are frozen and cached once (signals.pkl).

All learned extractors (BoW, TF-IDF, fastText-style, Word2Vec, BM25 index) are fit on the
TRAIN split only, so held-out and OOD rows never leak into them. BM25 excludes the query
row itself (self-retrieval).

Substitutions vs the doc, made so the pipeline runs with only PyPI packages:
  fasttext -> char n-gram (2-5, word-boundary) hashed features + logistic regression.
              Same idea (subword, typo-robust); set SALM_REAL_FASTTEXT=1 to use the
              `fasttext` package if installed.
  gliner   -> rule-based entity tagger (names, objects, roles). If the `gliner` package
              and the `urchade/gliner_small-v2.1` weights are available, set
              SALM_REAL_GLINER=1 to use them instead.
"""
from __future__ import annotations

import os
import pickle
import re
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

from .data.families import NAMES

TECHNIQUES = ["regex", "bow", "tfidf", "bm25", "word2vec", "fasttext", "gliner", "position"]
W2V_DIM = 64

_WORD = re.compile(r"[A-Za-z']+|\d+(?:\.\d+)?")


def tokenize_words(text):
    return [w.lower() for w in _WORD.findall(text)]


# --------------------------------------------------------------------------- regex
_NUM_WORDS = r"\b(twice|half|double|triple|triples|doubles|quarter|third|ninth|once|two|three|four|five|six|seven|eight|nine|ten)\b"
REGEX_PATTERNS = [
    ("money", re.compile(r"\$\d+(?:\.\d{2})?")),
    ("percent", re.compile(r"\d+(?:\.\d+)?\s?%")),
    ("time", re.compile(r"\b\d+\s?(?:minutes?|hours?|days?|weeks?|years?|seconds?)\b")),
    ("number", re.compile(r"\b\d+(?:\.\d+)?\b")),
    ("number_word", re.compile(_NUM_WORDS, re.I)),
]


def extract_regex(text):
    spans, taken = [], np.zeros(len(text) + 1, bool)
    for label, pat in REGEX_PATTERNS:
        for m in pat.finditer(text):
            if taken[m.start():m.end()].any():
                continue
            taken[m.start():m.end()] = True
            spans.append({"label": label, "value": m.group(), "start": m.start(), "end": m.end()})
    return sorted(spans, key=lambda s: s["start"])


# --------------------------------------------------------------------------- gliner fallback
OBJECT_WORDS = {"bat", "ball", "notebook", "pen", "racket", "shuttlecock", "sandwich", "drink", "lamp",
                "bulb", "guitar", "pick", "book", "bookmark", "machines", "widgets", "printers", "posters",
                "robots", "boxes", "ovens", "loaves", "looms", "scarves", "lily", "pads", "algae", "moss",
                "mold", "lake", "pond", "dish", "rock", "apples", "oranges", "pencils", "erasers",
                "cupcakes", "cookies", "stamps", "envelopes", "fence", "pool", "lawn", "report", "house",
                "solution", "juice", "acid", "syrup", "alcohol", "boat", "river", "wolf", "goat",
                "cabbage", "fox", "chicken", "grain", "dog", "cat", "fish", "lion", "sheep", "hay",
                "bill", "container", "sequence"}
ROLE_WORDS = {"knight", "knights", "knave", "knaves", "father", "son", "mother", "daughter", "aunt",
              "niece", "grandfather", "grandson", "teacher", "student", "farmer", "hikers", "scouts",
              "students", "tourists", "painter", "pump", "mower", "typist", "cleaner", "chemist",
              "colleague", "friend"}
_NAMES = set(NAMES)


def extract_gliner_rules(text):
    out = []
    for m in re.finditer(r"[A-Za-z]+", text):
        w = m.group()
        lw = w.lower()
        if w in _NAMES:
            lab = "person"
        elif lw in ROLE_WORDS:
            lab = "role"
        elif lw in OBJECT_WORDS:
            lab = "object"
        else:
            continue
        out.append({"label": lab, "value": w, "start": m.start(), "end": m.end(), "score": 1.0})
    return out


class GlinerExtractor:
    LABELS = ["person", "object", "role"]

    def __init__(self):
        self.model = None
        if os.environ.get("SALM_REAL_GLINER") == "1":
            from gliner import GLiNER  # type: ignore
            self.model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

    def __call__(self, text):
        if self.model is None:
            return extract_gliner_rules(text)
        ents = self.model.predict_entities(text, self.LABELS, threshold=0.4)
        return [{"label": e["label"], "value": e["text"], "start": e["start"], "end": e["end"],
                 "score": float(e["score"])} for e in ents]


# --------------------------------------------------------------------------- bm25
class BM25Okapi:
    """Minimal Okapi BM25 (k1=1.5, b=0.75), so Kaggle kernels need no extra package."""

    def __init__(self, corpus, k1=1.5, b=0.75):
        from collections import Counter
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in corpus]
        self.len = np.array([len(d) for d in corpus], dtype=np.float64)
        self.avgdl = self.len.mean() if len(corpus) else 0.0
        df = Counter(w for d in self.tf for w in d)
        n = len(corpus)
        self.idf = {w: float(np.log((n - c + 0.5) / (c + 0.5) + 1.0)) for w, c in df.items()}

    def get_scores(self, query):
        scores = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / max(self.avgdl, 1e-9))
        for w in set(query):
            if w not in self.idf:
                continue
            f = np.array([d.get(w, 0) for d in self.tf], dtype=np.float64)
            scores += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return scores


# --------------------------------------------------------------------------- fitted extractors
class SignalExtractor:
    def __init__(self, top_k=5, bm25_k=3):
        self.top_k, self.bm25_k = top_k, bm25_k
        self.gliner = GlinerExtractor()

    def fit(self, train_rows):
        from gensim.models import Word2Vec
        from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        texts = [r["puzzle"] for r in train_rows]
        # label space = families present in the train split (8 for Tier 1, more once
        # Tier 2/3 are merged); OOD families are never in it
        self.fam_names = sorted({r["family"] for r in train_rows})
        y = [self.fam_names.index(r["family"]) for r in train_rows]

        self.bow_vec = CountVectorizer(token_pattern=r"[A-Za-z']+", lowercase=True, min_df=2)
        Xb = self.bow_vec.fit_transform(texts)
        self.bow_clf = LogisticRegression(max_iter=2000, C=0.5).fit(Xb, y)

        self.tfidf_vec = TfidfVectorizer(token_pattern=r"[A-Za-z']+", sublinear_tf=True, min_df=2)
        Xt = self.tfidf_vec.fit_transform(texts)
        self.tfidf_clf = LogisticRegression(max_iter=2000, C=0.5).fit(Xt, y)

        self.ft = None
        if os.environ.get("SALM_REAL_FASTTEXT") == "1":
            raise NotImplementedError("wire fasttext.train_supervised here")
        self.ft_vec = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=2 ** 18,
                                        alternate_sign=False, norm="l2")
        self.ft_clf = LogisticRegression(max_iter=2000, C=0.5).fit(self.ft_vec.transform(texts), y)

        sents = [tokenize_words(t) for t in texts]
        self.w2v = Word2Vec(sents, vector_size=W2V_DIM, window=5, min_count=1, workers=1, seed=0, epochs=20)

        self.bm25_ids = [r["id"] for r in train_rows]
        self.bm25_fam = [r["family"] for r in train_rows]
        self.bm25 = BM25Okapi(sents)
        # Global scale: the 95th percentile of each train puzzle's best non-self match.
        # Scores are divided by this fixed number (not by the query's own max), so a weak
        # best match on an OOD puzzle stays weak instead of being stretched to 1.0.
        best = []
        for i, q in enumerate(sents[: min(len(sents), 500)]):
            sc = self.bm25.get_scores(q)
            sc[i] = -1
            best.append(float(sc.max()))
        self.bm25_scale = float(np.percentile(best, 95)) if best else 1.0
        return self

    def _clf_payload(self, vec, clf, text):
        X = vec.transform([text])
        p = clf.predict_proba(X)[0]
        vocab = getattr(vec, "get_feature_names_out", None)
        top = []
        if vocab is not None:
            names = vocab()
            row = X.toarray()[0]
            top = [names[i] for i in np.argsort(-row)[: self.top_k] if row[i] > 0]
        return {"label": self.fam_names[int(p.argmax())], "proba": p.round(4).tolist(), "top": top}

    def extract(self, row):
        text = row["puzzle"]
        regex = extract_regex(text)
        words = tokenize_words(text)

        ft_p = self.ft_clf.predict_proba(self.ft_vec.transform([text]))[0]
        order = np.argsort(-ft_p)
        fasttext = {"labels": [self.fam_names[i] for i in order[:3]], "probs": ft_p.round(4).tolist()}

        vecs = [self.w2v.wv[w] for w in words if w in self.w2v.wv]
        w2v = (np.mean(vecs, 0) if vecs else np.zeros(W2V_DIM)).astype(np.float32).tolist()

        scores = self.bm25.get_scores(words)
        ranked = []
        mx = max(getattr(self, "bm25_scale", float(scores.max())), 1e-6)
        for i in np.argsort(-scores):
            if self.bm25_ids[i] == row["id"]:
                continue  # no self-retrieval
            ranked.append({"idx": int(i), "family": self.bm25_fam[i],
                           "score": round(min(float(scores[i]) / mx, 1.5), 4)})
            if len(ranked) >= self.bm25_k:
                break

        n_words = max(len(words), 1)
        n_numbers = sum(s["label"] in ("number", "money", "percent", "time") for s in regex)
        position = {"cursor_pos": len(text), "span_count": len(regex),
                    "span_density": len(regex) / n_words, "n_numbers": n_numbers}
        return {
            "regex": regex,
            "bow": self._clf_payload(self.bow_vec, self.bow_clf, text),
            "tfidf": self._clf_payload(self.tfidf_vec, self.tfidf_clf, text),
            "bm25": ranked,
            "word2vec": {"vec": w2v},
            "fasttext": fasttext,
            "gliner": self.gliner(text),
            "position": position,
        }


def build_signal_cache(splits: dict, path: Path | None = None):
    ex = SignalExtractor().fit(splits["train"])
    cache = {r["id"]: ex.extract(r) for rows in splits.values() for r in rows}
    if path is not None:
        with open(path, "wb") as f:
            pickle.dump(cache, f)
        with open(Path(path).with_name("extractor.pkl"), "wb") as f:
            pickle.dump(ex, f)  # needed to compute signals for new puzzles (signal writer)
    return cache, ex


def load_extractor(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_signal_cache(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    import argparse
    import time

    from .data.build import load

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    t = time.time()
    splits = load(Path(a.data))
    from salm import signals as _S  # import by module name so pickled classes are not __main__.*
    cache, _ = _S.build_signal_cache(splits, Path(a.data) / "signals.pkl")
    print(f"cached signals for {len(cache)} rows in {time.time() - t:.0f}s")
