"""Score retrievers on the held-out questions:  python -m stair.evaluate"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .pdf import Document, load_pdf

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Result:
    name: str
    recall1: float
    recall5: float
    mrr: float
    chapter1: float  # top hit is in the right chapter
    ms_per_query: float
    per_q: list = field(default_factory=list, repr=False)


def load_questions(path: Path | None = None) -> list[dict]:
    path = path or ROOT / "data" / "questions.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def load_docs(names=("flask-guide", "click-guide")) -> dict[str, Document]:
    return {n: load_pdf(ROOT / "samples" / f"{n}.pdf") for n in names}


def chapter(doc: Document, sid: int) -> int:
    s = doc.sections[sid]
    while s.parent is not None:
        s = doc.sections[s.parent]
    return s.sid


def evaluate(make, docs: dict[str, Document], questions: list[dict], k: int = 5) -> Result:
    built = {n: make(d) for n, d in docs.items()}
    name = next(iter(built.values())).name
    hits1, hits5, rr, ch, per = [], [], [], [], []
    t0 = time.perf_counter()
    for q in questions:
        doc = docs[q["doc"]]
        gold = doc.by_path(q["path"]).sid
        ranked = [int(x) for x in built[q["doc"]].search(q["q"], k=k)]
        rank = ranked.index(gold) + 1 if gold in ranked else None
        hits1.append(rank == 1)
        hits5.append(rank is not None)
        rr.append(1.0 / rank if rank else 0.0)
        ch.append(bool(ranked) and chapter(doc, ranked[0]) == chapter(doc, gold))
        per.append({"q": q["q"], "gold": q["path"], "top": doc.sections[ranked[0]].path_str if ranked else None, "rank": rank})
    ms = 1000 * (time.perf_counter() - t0) / len(questions)
    return Result(name, float(np.mean(hits1)), float(np.mean(hits5)), float(np.mean(rr)), float(np.mean(ch)), ms, per)


def paired_bootstrap(a: Result, b: Result, n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Recall@1 difference a-b with a 95% paired bootstrap interval over questions."""
    x = np.array([p["rank"] == 1 for p in a.per_q], float) - np.array([p["rank"] == 1 for p in b.per_q], float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def table(results: list[Result]) -> str:
    rows = ["| retriever | Recall@1 | Recall@5 | MRR | right chapter @1 | ms/query |", "|---|---|---|---|---|---|"]
    for r in results:
        rows.append(f"| {r.name} | {r.recall1:.1%} | {r.recall5:.1%} | {r.mrr:.3f} | {r.chapter1:.1%} | {r.ms_per_query:.1f} |")
    return "\n".join(rows)


def main() -> int:
    from .baselines import BM25, Dense, StructBM25, TfIdf
    from .stair import DSILite, StairLite

    docs, qs = load_docs(), load_questions()
    results = [evaluate(m, docs, qs) for m in (BM25, TfIdf, Dense, DSILite, StairLite, StructBM25)]
    out = ROOT / "docs" / "results.json"
    out.write_text(json.dumps([{k: v for k, v in r.__dict__.items()} for r in results], indent=1))
    print(f"{len(qs)} held-out questions over {sum(len(d.sections) for d in docs.values())} sections\n")
    print(table(results))
    print("\nRecall@1 difference vs BM25 (95% paired bootstrap CI):")
    for r in results[1:]:
        d, lo, hi = paired_bootstrap(r, results[0])
        print(f"  {r.name:26s} {d:+.1%}  [{lo:+.1%}, {hi:+.1%}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
