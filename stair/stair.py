"""STAIR-lite: learn to navigate the table of contents.

Section identity = its TOC path. At every node of the outline a small classifier decides, for a
question, whether the answer is *here* or down one of the children. Retrieval is beam search from
the root, scoring each path by the sum of log-probabilities along it, exactly the constrained
decoding over hierarchical ids that STAIR does with an LLM, but with per-node linear models.

DSILite is the same learner with flat ids (one big classifier over all sections): the paper's DSI
baseline. Comparing the two isolates what the structure buys.
"""
from __future__ import annotations

import heapq
import math

import numpy as np
from scipy import sparse

from .baselines import section_text
from .pdf import Document
from .practice import practice_questions
from .text import tokens

ROOT = -1


def grams(t: str) -> list[str]:
    w = tokens(t)
    return w + [a + " " + b for a, b in zip(w, w[1:])]


def _features(texts_for_vocab):
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer=grams, sublinear_tf=True, min_df=1)
    vec.fit(texts_for_vocab)
    return vec


def _logreg(X, y, C):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=C, max_iter=2000).fit(X, y)


class _Train:
    """Practice questions + the section's own text (its 'title + body' as one more example)."""

    def __init__(self, doc: Document, practice):
        self.q = [q for q, _ in practice] + [section_text(doc, s.sid) for s in doc.sections]
        self.y = np.array([sid for _, sid in practice] + [s.sid for s in doc.sections])


class DSILite:
    name = "DSI-lite (flat ids)"

    def __init__(self, doc: Document, practice=None, C: float = 2.0):
        self.doc = doc
        practice = practice if practice is not None else practice_questions(doc)
        tr = _Train(doc, practice)
        self.vec = _features(tr.q)
        self.clf = _logreg(self.vec.transform(tr.q), tr.y, C)

    def scores(self, query: str) -> np.ndarray:
        p = self.clf.predict_log_proba(self.vec.transform([query]))[0]
        out = np.full(len(self.doc.sections), -1e9)
        out[self.clf.classes_] = p
        return out

    def search(self, query: str, k: int = 5) -> list[int]:
        return list(np.argsort(-self.scores(query), kind="stable")[:k])


class StairLite:
    name = "STAIR-lite (TOC paths)"

    def __init__(self, doc: Document, practice=None, C: float = 2.0, beam: int = 8):
        self.doc, self.beam = doc, beam
        practice = practice if practice is not None else practice_questions(doc)
        tr = _Train(doc, practice)
        self.vec = _features(tr.q)
        X = self.vec.transform(tr.q)
        # route label of each training example at each node: the child whose subtree holds the target
        anc = {s.sid: self._ancestors(s.sid) for s in doc.sections}
        self.models: dict[int, tuple] = {}
        kids = {ROOT: doc.roots(), **{s.sid: s.children for s in doc.sections}}
        for node, children in kids.items():
            if not children:
                continue
            rows, labels = [], []
            for i, target in enumerate(tr.y):
                path = anc[int(target)]  # root-to-target list of sids
                if node == ROOT:
                    rows.append(i)
                    labels.append(path[0])
                elif node in path:
                    j = path.index(node)
                    rows.append(i)
                    labels.append(path[j + 1] if j + 1 < len(path) else node)  # label == node means "stop here"
            labels = np.array(labels)
            if len(set(labels)) == 1:
                self.models[node] = ("const", int(labels[0]))
            else:
                self.models[node] = ("clf", _logreg(X[rows], labels, C))

    def _ancestors(self, sid: int) -> list[int]:
        out = [sid]
        while self.doc.sections[out[-1]].parent is not None:
            out.append(self.doc.sections[out[-1]].parent)
        return out[::-1]

    def _step(self, node: int, xq) -> list[tuple[int, float]]:
        kind, m = self.models[node]
        if kind == "const":
            return [(m, 0.0)]
        lp = m.predict_log_proba(xq)[0]
        return list(zip(m.classes_.tolist(), lp.tolist()))

    def navigate(self, query: str, k: int = 5):
        """Beam search over the outline. Returns [(sid, logprob, path_of_decisions)]."""
        xq = self.vec.transform([query])
        beam = [(0.0, ROOT, [])]
        finished: list[tuple[float, int, list]] = []
        while beam:
            nxt = []
            for score, node, trail in beam:
                if node != ROOT and node not in self.models:  # leaf reached
                    finished.append((score, node, trail))
                    continue
                for child, lp in self._step(node, xq):
                    if child == node:  # stop at this internal node
                        finished.append((score + lp, node, trail + [(node, lp)]))
                    else:
                        nxt.append((score + lp, child, trail + [(child, lp)]))
            beam = heapq.nlargest(self.beam, nxt, key=lambda t: t[0])
        finished.sort(key=lambda t: -t[0])
        seen, out = set(), []
        for score, sid, trail in finished:
            if sid not in seen:
                seen.add(sid)
                out.append((sid, score, trail))
        return out[:k]

    def search(self, query: str, k: int = 5) -> list[int]:
        res = [sid for sid, _, _ in self.navigate(query, k=max(k, self.beam))]
        return res[:k]
