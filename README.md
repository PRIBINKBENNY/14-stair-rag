# 14 · stair-rag

**Find the right section of a long PDF by walking its table of contents, the way a person does. On a laptop CPU.**

![Ask a PDF: STAIR walks the outline, lands on page 61, and BM25 agrees](docs/ask_flask.png)

A from-scratch, CPU-only take on **STAIR** (*STructure Aware Information Retriever*, Kumar et al., [arXiv:2609.03874](https://arxiv.org/abs/2609.03874), 2026).
The paper's insight: a book already tells you where things are. Its table of contents is a ready-made hierarchical index,
so a retriever can learn to answer "which section answers this?" by navigating `Chapter > Section > Subsection` instead
of matching words against thousands of flat chunks. The paper fine-tunes Mistral-7B on a GPU. This repo asks:
**how much of that idea survives with no GPU, no API key, and a test set nobody tuned on?**

## Iterations

| version | what changed | headline result |
|---|---|---|
| [v0.1](../../tree/v0.1) | bookmarked-PDF loader, two real manuals, **156 hand-written held-out questions**, BM25 / TF-IDF / LSA baselines | best flat retriever: **52.6%** exact section @1 |
| [v0.2](../../tree/v0.2) | **STAIR-lite**: offline practice questions, TOC paths as ids, a router at every outline node, beam search; **DSI-lite** baseline | on the deep Flask outline, TOC ids pick the right chapter **+9 pts** vs flat ids |
| [v0.3](../../tree/v0.3) | **Struct-BM25**, paired-bootstrap CIs, cross-document tuning check, **agreement = confidence**, `stair.ask` CLI, figures | when STAIR and BM25 agree the answer is right **70%** of the time (vs 38%) |

## Try it

```bash
pip install pymupdf numpy scikit-learn matplotlib
python -m stair.ask samples/flask-guide.pdf "send logs to the admins by email when something breaks" --png answer.png
python -m stair.ask path/to/any-bookmarked.pdf "your question"
```

```
Q: send logs to the admins by email when something breaks

Navigation:
  Logging   (p=0.22)
     └─ Email Errors to Admins   (p=0.43)

STAIR-lite top sections:
  1. Logging > Email Errors to Admins  [page 61]
  2. Handling Application Errors > Logging  [page 58]
  ...
Both agree -> confident (right 70% of the time on our benchmark):
  Logging > Email Errors to Admins (page 61)
```

The first question on a new PDF trains the models (≈40 s for 160 pages); after that they're cached.

## How it works

| piece | file | what it does |
|---|---|---|
| outline reader | [`pdf.py`](stair/pdf.py) | turns PDF bookmarks into a section tree and assigns every text block to the section it falls under |
| practice questions | [`practice.py`](stair/practice.py) | ~24 doc2query-style queries per section (heading variants, distinctive sentences, code identifiers, keyword bundles) + 30-word passages. Set `STAIR_LLM_BASE_URL / _API_KEY / _MODEL` and an OpenAI-compatible model writes extra ones, as in the paper |
| STAIR-lite | [`stair.py`](stair/stair.py) | a section's id **is** its TOC path. Every outline node gets a classifier ("answer here, or under which child?"); retrieval is beam search scoring paths by summed log-probabilities |
| DSI-lite | [`stair.py`](stair/stair.py) | identical learner and data, flat ids: the paper's DSI baseline, isolating what the structure buys |
| Struct-BM25 | [`baselines.py`](stair/baselines.py) | BM25 plus evidence from how well each enclosing chapter/section matches as a whole; uses the outline, needs no training |

The held-out questions are never used for training or generation.

## Results

**Test bench:** *The Flask Guide* (162 pages, 361 outline entries) and *The Click Guide* (140 entries), real manuals rendered to
bookmarked PDFs from their BSD-3 docs. **156 questions** phrased the way users ask ("my proxy only allows GET and POST; how do I
send PATCH?"), each labelled with the exact section that answers it.

![Results](docs/results.png)

| retriever | Recall@1 | Recall@5 | MRR | right chapter @1 | ms/query |
|---|---|---|---|---|---|
| BM25 | 52.6% | 81.4% | 0.635 | 69.9% | 0.3 |
| TF-IDF | 42.3% | 80.1% | 0.568 | 67.3% | 0.8 |
| Dense (LSA) | 43.6% | 80.1% | 0.573 | 71.8% | 0.9 |
| DSI-lite (flat ids) | 46.2% | 73.1% | 0.560 | 67.9% | 0.6 |
| STAIR-lite (TOC paths) | 46.8% | 76.9% | 0.570 | 72.4% | 1.7 |
| **Struct-BM25** (ancestors) | **55.1%** | **82.7%** | **0.655** | 72.4% | 0.9 |

Recall@1 difference vs BM25, with 95% paired bootstrap intervals:

| | Δ R@1 | 95% CI |
|---|---|---|
| DSI-lite | −6.4% | [−14.1%, +1.3%] |
| STAIR-lite | −5.8% | [−14.1%, +2.6%] |
| Struct-BM25 | +2.6% | [−1.3%, +7.1%] |

### Finding 1: structure helps a learned index, when the outline is deep

![Depth](docs/depth.png)

Same learner, same training data, only the ids differ. On Flask's 4-level outline, TOC-path ids pick the right chapter
**75% vs 66%** of the time and the exact section 49% vs 45%. On Click's shallow outline there's little hierarchy to exploit
and the extra routing decisions cost accuracy. This is the paper's STAIR-vs-DSI result, reproduced at small scale, with the
caveat that it depends on outline depth.

### Finding 2: agreement is a free confidence signal

![Agreement](docs/agreement.png)

STAIR-lite and Struct-BM25 make different kinds of mistakes. When their top picks match (54% of questions) the answer is right
**70%** of the time; when they differ, only 38%, but one of the two is right 57% of the time. So `stair.ask` says *confident*
or *check both*, which is more useful than a single ranked list that's wrong half the time.

### What didn't work (and why that matters)

* **Learned routing doesn't beat BM25 on a CPU.** The paper's gains come from a 7B LLM making every routing decision with real
  language understanding. Linear models trained on synthetic queries can't, and STAIR-lite trails BM25 by ~6 points.
* **Fusing STAIR with BM25** (reciprocal-rank fusion, score fusion, "STAIR picks chapters, BM25 picks sections") never beat BM25.
* **Struct-BM25's +2.6 pts is not significant.** Its interval crosses zero, and when its weight is tuned on one manual and tested
  on the other, the gain disappears (Flask 53.7% vs 54.6%; Click tie). It's shipped because it's cheap and never hurt, not because
  it's proven better.

The honest summary: **the structure idea is real, but its big wins need an LLM.** On a CPU, the outline is best used for
*explaining* where an answer lives and for *knowing when to trust it*.

## Reproduce

```bash
python -m stair.evaluate    # table + bootstrap CIs  (~2 min)
python -m stair.agreement   # confidence analysis
python -m stair.viz         # figures in docs/
pytest -q
```

Sample PDFs are derived from the Flask and Click documentation (© Pallets, BSD-3, licences in [`samples/`](samples)).
`tools/build_samples.py` rebuilds them from the source distributions.
