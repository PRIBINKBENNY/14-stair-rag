# 14 · stair-rag

**Find the right section of a long PDF by walking its table of contents, the way a person does.**

A from-scratch, CPU-only take on **STAIR** (*STructure Aware Information Retriever*, Kumar et al., arXiv:2609.03874, 2026).
The paper's insight: a book already tells you where things are. Its table of contents is a ready-made hierarchical
index, so a retriever can learn to answer "which section answers this?" by navigating
`Chapter > Section > Subsection` instead of matching your words against thousands of flat chunks.

The paper fine-tunes a 7B LLM on a GPU. This repo asks: **how much of that idea survives on a laptop, with no GPU and no API key?**

**Status: v0.2, STAIR-lite and the DSI comparison.**

## The test bench

| | |
|---|---|
| documents | two real manuals rendered to bookmarked PDFs: **The Flask Guide** (162 pages, 361 outline entries) and **The Click Guide** (140 entries), built from the projects' BSD-3 docs |
| questions | **156 hand-written, held-out questions** phrased the way a user would ask ("my proxy only allows GET and POST; how do I send PATCH?"), each labelled with the exact section that answers it |
| metric | Recall@1 (top hit is the exact section), Recall@5, MRR, and whether the top hit is at least in the right chapter |

Any PDF with bookmarks works: `stair/pdf.py` reads the outline into a tree and assigns every text block to the section it falls under.

## v0.1 baselines (structure-blind)

| retriever | Recall@1 | Recall@5 | MRR | right chapter @1 | ms/query |
|---|---|---|---|---|---|
| BM25 | 52.6% | 81.4% | 0.635 | 69.9% | 0.3 |
| TF-IDF | 42.3% | 80.1% | 0.568 | 67.3% | 0.6 |
| Dense (LSA) | 43.6% | 80.1% | 0.573 | 71.8% | 0.7 |

Even the best flat retriever puts the wrong section first almost half the time, and the wrong *chapter* first 30% of the time.
That's the gap STAIR targets.

```bash
pip install pymupdf numpy scikit-learn
python -m stair.evaluate
pytest -q
```

Sample PDFs are derived from the Flask and Click documentation (© Pallets, BSD-3, licences in `samples/`). `tools/build_samples.py` rebuilds them.

## v0.2: STAIR-lite

Three pieces, all CPU, all in [`stair/`](stair):

1. **Practice questions** ([`practice.py`](stair/practice.py)). The paper has an LLM write questions per section. Offline we generate
   ~24 doc2query-style queries per section (heading variants, the section's most distinctive sentences, code identifiers,
   keyword bundles) plus overlapping 30-word passages. If you set `STAIR_LLM_BASE_URL / _API_KEY / _MODEL`, an
   OpenAI-compatible model writes extra questions, as in the paper. The held-out test questions are never used.
2. **TOC paths as ids.** A section *is* its path: `Quickstart > Routing > HTTP Methods`.
3. **Navigation** ([`stair.py`](stair/stair.py)). Every outline node gets a small classifier: "is the answer here, or under
   which child?". Retrieval is a beam search from the root that scores each path by summed log-probabilities, the CPU
   analogue of STAIR's constrained decoding over hierarchical ids.

To isolate what the structure buys, **DSI-lite** uses the identical learner and training data but flat ids (one classifier over
all sections), which is the paper's DSI baseline.

| retriever | Recall@1 | Recall@5 | MRR | right chapter @1 | ms/query |
|---|---|---|---|---|---|
| BM25 | 52.6% | 81.4% | 0.635 | 69.9% | 0.3 |
| TF-IDF | 42.3% | 80.1% | 0.568 | 67.3% | 0.8 |
| Dense (LSA) | 43.6% | 80.1% | 0.573 | 71.8% | 0.8 |
| DSI-lite (flat ids) | 46.2% | 73.1% | 0.560 | 67.9% | 0.5 |
| **STAIR-lite (TOC paths)** | 46.8% | 76.9% | 0.570 | **72.4%** | 1.8 |

**Structure helps where the outline is deep.** Split by document:

| | DSI-lite R@1 / chapter | STAIR-lite R@1 / chapter |
|---|---|---|
| Flask (361 entries, 4 levels) | 45.4% / 65.7% | **49.1% / 75.0%** |
| Click (140 entries, mostly 2 levels) | 47.9% / 72.9% | 41.7% / 66.7% |

On the deep Flask outline, TOC-path ids pick the right chapter **9 points more often** than flat ids. On the shallow Click outline,
there's little hierarchy to exploit and the extra decisions cost accuracy.

**Honest gap:** neither learned index beats BM25 here. The paper's STAIR fine-tunes Mistral-7B, which brings real language
understanding to every routing decision; linear models trained on synthetic queries can't. v0.3 combines the two signals.

Training time on a laptop CPU: about 40 s for the Flask guide.
