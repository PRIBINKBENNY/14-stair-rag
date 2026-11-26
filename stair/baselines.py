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
