"""Flat retrievers that ignore document structure: every section is just a bag of text.

These stand in for the paper's BM25 and dense (DPR) baselines. The dense one is LSA over TF-IDF so
it runs anywhere with no model download; it plays the same role (semantic-ish vector match).
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .pdf import Document
from .text import tokens


def section_text(doc: Document, sid: int, with_title: bool = True) -> str:
    s = doc.sections[sid]
    return (" ".join(s.path) + " " if with_title else "") + s.text


class BM25:
    name = "BM25"

    def __init__(self, doc: Document, k1: float = 1.5, b: float = 0.75):
        self.doc = doc
        self.k1, self.b = k1, b
        self.toks = [tokens(section_text(doc, s.sid)) for s in doc.sections]
        self.tf = [Counter(t) for t in self.toks]
        self.len = np.array([len(t) for t in self.toks], float)
        self.avg = self.len.mean() if len(self.len) else 1.0
        df = Counter(w for t in self.toks for w in set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokens(query)
        out = np.zeros(len(self.toks))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            out[i] = sum(self.idf.get(w, 0.0) * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
        return out

    def search(self, query: str, k: int = 5) -> list[int]:
        return list(np.argsort(-self.scores(query), kind="stable")[:k])


class TfIdf:
    name = "TF-IDF"

    def __init__(self, doc: Document, ngram=(1, 2)):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.doc = doc
        self.vec = TfidfVectorizer(analyzer=lambda t: self._grams(t, ngram), sublinear_tf=True)
        self.X = self.vec.fit_transform([section_text(doc, s.sid) for s in doc.sections])

    @staticmethod
    def _grams(text, ngram):
        t = tokens(text)
        out = list(t)
        if ngram[1] >= 2:
            out += [a + " " + b for a, b in zip(t, t[1:])]
        return out

    def scores(self, query: str) -> np.ndarray:
        return (self.X @ self.vec.transform([query]).T).toarray().ravel()

    def search(self, query: str, k: int = 5) -> list[int]:
        return list(np.argsort(-self.scores(query), kind="stable")[:k])


class Dense:
    """LSA embeddings (TF-IDF -> truncated SVD -> cosine)."""

    name = "Dense (LSA)"

    def __init__(self, doc: Document, dim: int = 128, seed: int = 0):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.doc = doc
        self.vec = TfidfVectorizer(analyzer=tokens, sublinear_tf=True)
        X = self.vec.fit_transform([section_text(doc, s.sid) for s in doc.sections])
        self.svd = TruncatedSVD(n_components=min(dim, X.shape[0] - 1, X.shape[1] - 1), random_state=seed)
        E = self.svd.fit_transform(X)
        self.E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    def scores(self, query: str) -> np.ndarray:
        q = self.svd.transform(self.vec.transform([query]))[0]
        return self.E @ (q / (np.linalg.norm(q) + 1e-9))

    def search(self, query: str, k: int = 5) -> list[int]:
        return list(np.argsort(-self.scores(query), kind="stable")[:k])


class StructBM25(BM25):
    """BM25 plus evidence from the section's ancestors (how well each enclosing chapter/section matches as a whole).

    Uses the outline but needs no training. `weight` was chosen on one manual and checked on the other (see README).
    """

    name = "Struct-BM25 (ancestors)"

    def __init__(self, doc: Document, weight: float = 0.5):
        super().__init__(doc)
        self.weight = weight
        self.sub = BM25.__new__(BM25)
        self.sub.doc, self.sub.k1, self.sub.b = doc, 1.2, 0.75
        self.sub.toks = [tokens(" ".join(s.path) + " " + doc.subtree_text(s.sid)) for s in doc.sections]
        self.sub.tf = [Counter(t) for t in self.sub.toks]
        self.sub.len = np.array([len(t) for t in self.sub.toks], float)
        self.sub.avg = self.sub.len.mean()
        df = Counter(w for t in self.sub.toks for w in set(t))
        n = len(self.sub.toks)
        self.sub.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.anc = []
        for s in doc.sections:
            a, p = [], s.parent
            while p is not None:
                a.append(p)
                p = doc.sections[p].parent
            self.anc.append(a)

    def scores(self, query: str) -> np.ndarray:
        z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731
        own, sub = z(super().scores(query)), z(self.sub.scores(query))
        return own + self.weight * np.array([max((sub[j] for j in a), default=0.0) for a in self.anc])
