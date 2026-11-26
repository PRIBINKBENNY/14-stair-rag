"""Figures for the README:  python -m stair.viz  (run stair.evaluate and stair.agreement first)"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .evaluate import ROOT

INK, GOOD, BAD, MUTED, ACC = "#1d3557", "#2a9d8f", "#e63946", "#adb5bd", "#f4a261"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12})
    return plt


def results_chart(out: Path):
    plt = _plt()
    R = json.loads((ROOT / "docs" / "results.json").read_text())
    names = [r["name"] for r in R]
    r1 = [r["recall1"] for r in R]
    r5 = [r["recall5"] for r in R]
    # bootstrap CI for recall@1
    rng = np.random.default_rng(0)
    ci = []
    for r in R:
        x = np.array([p["rank"] == 1 for p in r["per_q"]], float)
        b = rng.choice(x, size=(3000, len(x))).mean(1)
        ci.append((x.mean() - np.percentile(b, 2.5), np.percentile(b, 97.5) - x.mean()))
    col = [MUTED, MUTED, MUTED, ACC, GOOD, INK]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    y = np.arange(len(names))[::-1]
    ax.barh(y + 0.2, r1, 0.38, color=col, xerr=np.array(ci).T, error_kw={"ecolor": "#555", "capsize": 3}, label="Recall@1")
    ax.barh(y - 0.2, r5, 0.38, color=col, alpha=0.35, label="Recall@5")
    for yy, a, b, (_, hi) in zip(y, r1, r5, ci):
        ax.text(a + hi + 0.012, yy + 0.2, f"{a:.0%}", va="center", fontsize=9.5, weight="bold")
        ax.text(b + 0.01, yy - 0.2, f"{b:.0%}", va="center", fontsize=9, color="#555")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of 156 held-out questions (bars: Recall@1 with 95% CI, faded: Recall@5)")
    ax.set_title("Which retriever finds the exact section?", loc="left")
    fig.tight_layout()
    fig.savefig(out / "results.png", dpi=110, facecolor="white")
    plt.close(fig)


def depth_chart(out: Path):
    plt = _plt()
    data = {"Flask guide\n361 entries, 4 levels": ((45.4, 65.7), (49.1, 75.0)),
            "Click guide\n140 entries, mostly 2 levels": ((47.9, 72.9), (41.7, 66.7))}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (k, (dsi, st)) in zip(axes, data.items()):
        x = np.arange(2)
        ax.bar(x - 0.18, dsi, 0.36, color=ACC, label="DSI-lite (flat ids)")
        ax.bar(x + 0.18, st, 0.36, color=GOOD, label="STAIR-lite (TOC paths)")
        for xx, a, b in zip(x, dsi, st):
            ax.text(xx - 0.18, a + 1, f"{a:.0f}", ha="center", fontsize=9)
            ax.text(xx + 0.18, b + 1, f"{b:.0f}", ha="center", fontsize=9, weight="bold")
        ax.set_xticks(x, ["exact section @1", "right chapter @1"])
        ax.set_title(k, fontsize=11)
        ax.set_ylim(0, 90)
    axes[0].set_ylabel("% of questions")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("Same learner, same data: TOC-path ids help when the outline is deep", weight="bold", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out / "depth.png", dpi=110, facecolor="white")
    plt.close(fig)


def agreement_chart(out: Path):
    plt = _plt()
    a = json.loads((ROOT / "docs" / "agreement.json").read_text())
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    labels = [f"agree\n({a['agree_share']:.0%} of questions)", f"disagree\n({1 - a['agree_share']:.0%})", "disagree:\none of the two picks"]
    vals = [a["acc_when_agree"], a["acc_when_disagree"], a["pair_hit_when_disagree"]]
    bars = ax.bar(labels, vals, color=[GOOD, BAD, ACC], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", weight="bold")
    ax.set_ylim(0, 1)
    ax.set_ylabel("answer is the right section")
    ax.set_title("When STAIR and Struct-BM25 agree, trust it", loc="left")
    fig.tight_layout()
    fig.savefig(out / "agreement.png", dpi=110, facecolor="white")
    plt.close(fig)


def main() -> int:
    out = ROOT / "docs"
    results_chart(out)
    depth_chart(out)
    agreement_chart(out)
    from .ask import answer, render_png

    q = "send logs to the admins by email when something breaks"
    pdf = ROOT / "samples" / "flask-guide.pdf"
    render_png(pdf, answer(pdf, q), q, out / "ask_flask.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
