"""Ask a bookmarked PDF a question and see *where* the answer is and *how* it was found.

    python -m stair.ask samples/flask-guide.pdf "my proxy only allows GET and POST; how do I send PATCH?"
    python -m stair.ask my.pdf "question" --png answer.png

Trained models are cached next to the PDF's hash in ~/.cache/stair-rag, so only the first question is slow.
"""
from __future__ import annotations

import argparse
import hashlib
import pickle
import textwrap
from pathlib import Path

import numpy as np

from .baselines import StructBM25
from .pdf import Document, load_pdf
from .stair import StairLite

CACHE = Path.home() / ".cache" / "stair-rag"


def load_models(pdf: Path) -> tuple[Document, StairLite, StructBM25]:
    key = hashlib.sha1(pdf.read_bytes()).hexdigest()[:16]
    f = CACHE / f"{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    doc = load_pdf(pdf)
    models = (doc, StairLite(doc), StructBM25(doc))
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(models))
    return models


def answer(pdf: Path, question: str, k: int = 3) -> dict:
    doc, stair, bm = load_models(pdf)
    nav = stair.navigate(question, k=k)
    bm_top = [int(i) for i in np.argsort(-bm.scores(question))[:k]]
    best_sid, best_lp, trail = nav[0]
    return {
        "doc": doc,
        "trail": [(doc.sections[s].title, float(np.exp(lp))) for s, lp in trail],
        "stair": [(doc.sections[s].path_str, float(np.exp(lp)), doc.sections[s].page) for s, lp, _ in nav],
        "bm25": [(doc.sections[s].path_str, doc.sections[s].page) for s in bm_top],
        "agree": best_sid == bm_top[0],
        "best": doc.sections[best_sid] if best_sid == bm_top[0] else doc.sections[bm_top[0]],
        "stair_best": doc.sections[best_sid],
    }


def render_png(pdf: Path, res: dict, question: str, out: Path) -> None:
    import pymupdf
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sec = res["best"]
    d = pymupdf.open(str(pdf))
    page = d[sec.page - 1]
    for r in page.search_for(sec.title[:60])[:1]:
        annot = page.add_rect_annot(r + (-4, -3, 4, 3))
        annot.set_colors(stroke=(0.91, 0.22, 0.27))
        annot.set_border(width=2.2)
        annot.update()
    pix = page.get_pixmap(dpi=90)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    fig = plt.figure(figsize=(12.5, 7.6), facecolor="white")
    axL = fig.add_axes([0.02, 0.04, 0.45, 0.82])
    axR = fig.add_axes([0.5, 0.0, 0.48, 0.92])
    axR.imshow(img)
    axR.axis("off")
    axR.set_title(f"page {sec.page}", fontsize=10, color="#555")
    axL.axis("off")
    fig.text(0.02, 0.95, "Q: " + question, fontsize=13, weight="bold", color="#1d3557")
    y = 0.95
    axL.text(0, y, "STAIR walks the table of contents", fontsize=11.5, weight="bold", transform=axL.transAxes)
    y -= 0.09
    for depth, (title, p) in enumerate(res["trail"]):
        axL.text(0.03 + 0.06 * depth, y, ("└─ " if depth else "") + title, fontsize=11, transform=axL.transAxes,
                 color="#1d3557", family="DejaVu Sans")
        axL.text(0.97, y, f"p={p:.2f}", fontsize=10, transform=axL.transAxes, ha="right", color="#2a9d8f")
        y -= 0.075
    y -= 0.05
    axL.text(0, y, "Top sections", fontsize=11.5, weight="bold", transform=axL.transAxes)
    y -= 0.075
    for i, (path, p, pg) in enumerate(res["stair"]):
        for j, line in enumerate(textwrap.wrap(f"{i + 1}. {path}  (p.{pg})", 58)):
            axL.text(0.03, y, line, fontsize=9.5, transform=axL.transAxes, color="#333" if i else "#e63946")
            y -= 0.055
    y -= 0.04
    msg = (["STAIR and Struct-BM25 agree ✓  (confident)"] if res["agree"] else
           ["They disagree; answer shown is Struct-BM25's pick:"] + textwrap.wrap(res["bm25"][0][0], 58))
    for j, line in enumerate(msg):
        axL.text(0, y - 0.055 * j, line, fontsize=10.5, transform=axL.transAxes,
                 color="#2a9d8f" if res["agree"] else "#e76f51", weight="bold")
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pdf", type=Path)
    ap.add_argument("question")
    ap.add_argument("--png", type=Path)
    a = ap.parse_args(argv)
    res = answer(a.pdf, a.question)
    print(f"\nQ: {a.question}\n\nNavigation:")
    for depth, (title, p) in enumerate(res["trail"]):
        print(f"  {'   ' * depth}{'└─ ' if depth else ''}{title}   (p={p:.2f})")
    print("\nSTAIR-lite top sections:")
    for i, (path, p, pg) in enumerate(res["stair"], 1):
        print(f"  {i}. {path}  [page {pg}]")
    print("\nStruct-BM25 top sections:")
    for i, (path, pg) in enumerate(res["bm25"], 1):
        print(f"  {i}. {path}  [page {pg}]")
    best = res["best"]
    print(f"\n{'Both agree -> confident (right 70% of the time on our benchmark)' if res['agree'] else 'They disagree -> low confidence: check both picks (one of them is right 57% of the time). Showing Struct-BM25s pick'}:"
          f"\n  {best.path_str} (page {best.page})\n")
    print(textwrap.fill(best.text[:600] + ("..." if len(best.text) > 600 else ""), 100, initial_indent="  ",
                        subsequent_indent="  "))
    if a.png:
        render_png(a.pdf, res, a.question, a.png)
        print(f"\nwrote {a.png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
