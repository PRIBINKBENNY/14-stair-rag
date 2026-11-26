"""Practice questions: the training data STAIR learns from.

The paper asks an LLM to write questions for every section. Offline, we do a doc2query-style
approximation from the section itself: its heading, its most distinctive sentences, its code
identifiers and keyword bundles. If an OpenAI-compatible endpoint is configured
(STAIR_LLM_BASE_URL, STAIR_LLM_API_KEY, STAIR_LLM_MODEL) we ask it instead, like the paper.

None of this ever sees data/questions.jsonl.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter

from .pdf import Document
from .text import STOP, tokens

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_IDENT = re.compile(r"\b[a-z_][a-z0-9]*(?:[._][a-z0-9]+)+\b|\b[A-Z][a-z]+[A-Z]\w+\b|--[a-z][a-z-]+")


def _distinctive(doc: Document):
    df = Counter()
    toks = []
    for s in doc.sections:
        t = tokens(s.title + " " + s.text)
        toks.append(t)
        df.update(set(t))
    n = len(doc.sections)
    idf = {w: math.log(n / (1 + d)) + 1 for w, d in df.items()}
    return toks, idf


def offline_questions(doc: Document, per_section: int = 24, seed: int = 0) -> list[tuple[str, int]]:
    rng = random.Random(seed)
    toks, idf = _distinctive(doc)
    out: list[tuple[str, int]] = []
    for s in doc.sections:
        qs: list[str] = []
        title = s.title
        parent = s.path[-2] if len(s.path) > 1 else ""
        qs += [title, f"how do I {title.lower()}", f"{parent} {title}".strip(), f"what is {title.lower()}"]
        # distinctive sentences, cut to query length
        sents = [x for x in _SENT.split(s.text) if 5 <= len(x.split()) <= 60]
        def sal(x):
            t = tokens(x)
            return sum(idf.get(w, 0) for w in set(t)) / (1 + len(t)) ** 0.5
        for x in sorted(sents, key=sal, reverse=True)[:8]:
            words = [w for w in x.split() if w.lower().strip(".,:;()") not in STOP]
            if len(words) > 12:
                i = rng.randint(0, len(words) - 12)
                words = words[i:i + 12]
            qs.append(" ".join(words))
        # identifiers that appear in the section (code is a strong cue in manuals)
        idents = [m for m in _IDENT.findall(s.text) if len(m) > 4]
        for m, _ in Counter(idents).most_common(4):
            qs.append(f"{m.replace('_', ' ')} {title.lower()}")
        # keyword bundles from the section's most distinctive terms
        tf = Counter(toks[s.sid])
        top = [w for w, _ in sorted(tf.items(), key=lambda kv: -kv[1] * idf.get(kv[0], 0))[:14]]
        while len(qs) < per_section and top:
            qs.append(" ".join(rng.sample(top, k=min(len(top), rng.randint(2, 4)))))
        out += [(q, s.sid) for q in qs[:per_section]]
    return out


def passages(doc: Document, size: int = 30, step: int = 20) -> list[tuple[str, int]]:
    """Overlapping 30-word windows of each section: teaches the model the section's vocabulary."""
    out = []
    for s in doc.sections:
        w = s.text.split()
        for i in range(0, max(1, len(w) - size + 1), step):
            out.append((" ".join(w[i:i + size]), s.sid))
    return out


def llm_questions(doc: Document, per_section: int = 5) -> list[tuple[str, int]]:  # pragma: no cover - needs a server
    import urllib.request

    base, key, model = (os.environ[k] for k in ("STAIR_LLM_BASE_URL", "STAIR_LLM_API_KEY", "STAIR_LLM_MODEL"))
    out = []
    for s in doc.sections:
        prompt = (f"Write {per_section} different questions a user might ask that are answered by this section of "
                  f"a manual. One per line, no numbering.\n\nSection: {s.path_str}\n\n{s.text[:3000]}")
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.7}).encode()
        req = urllib.request.Request(base.rstrip("/") + "/chat/completions", body,
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        text = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"]
        out += [(l.strip("-*0123456789. ").strip(), s.sid) for l in text.splitlines() if len(l.strip()) > 8]
    return out


def practice_questions(doc: Document, **kw) -> list[tuple[str, int]]:
    qs = offline_questions(doc, **kw) + passages(doc)
    if all(os.environ.get(k) for k in ("STAIR_LLM_BASE_URL", "STAIR_LLM_API_KEY", "STAIR_LLM_MODEL")):
        qs += llm_questions(doc)
    return qs
