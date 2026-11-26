# 14 · stair-rag

**Find the right section of a long PDF by walking its table of contents, the way a person does.**

A from-scratch, CPU-only take on **STAIR** (*STructure Aware Information Retriever*, Kumar et al., arXiv:2609.03874, 2026).
The paper's insight: a book already tells you where things are. Its table of contents is a ready-made hierarchical
index, so a retriever can learn to answer "which section answers this?" by navigating
`Chapter > Section > Subsection` instead of matching your words against thousands of flat chunks.

The paper fine-tunes a 7B LLM on a GPU. This repo asks: **how much of that idea survives on a laptop, with no GPU and no API key?**

**Status: v0.1, corpus, test set and baselines.**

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
