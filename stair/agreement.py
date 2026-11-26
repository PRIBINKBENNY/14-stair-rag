"""Is STAIR/BM25 agreement a confidence signal?  python -m stair.agreement"""
from __future__ import annotations

import json

import numpy as np

from .baselines import StructBM25
from .evaluate import ROOT, load_docs, load_questions
from .stair import StairLite


def analyse():
    docs, qs = load_docs(), load_questions()
    M = {n: (StairLite(d), StructBM25(d)) for n, d in docs.items()}
    rows = []
    for q in qs:
        d = docs[q["doc"]]
        gold = d.by_path(q["path"]).sid
        st, bm = M[q["doc"]]
        s_top = st.navigate(q["q"], k=2)
        b_rank = [int(i) for i in np.argsort(-bm.scores(q["q"]))[:2]]
        top2 = list(dict.fromkeys([b_rank[0], s_top[0][0]]))
        rows.append({"agree": s_top[0][0] == b_rank[0], "bm_right": b_rank[0] == gold, "pair_hit": gold in top2})
    agree = [r for r in rows if r["agree"]]
    dis = [r for r in rows if not r["agree"]]
    out = {
        "n": len(rows),
        "agree_share": len(agree) / len(rows),
        "acc_when_agree": float(np.mean([r["bm_right"] for r in agree])),
        "acc_when_disagree": float(np.mean([r["bm_right"] for r in dis])),
        "pair_hit_when_disagree": float(np.mean([r["pair_hit"] for r in dis])),
    }
    (ROOT / "docs" / "agreement.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    o = analyse()
    print(f"agree on {o['agree_share']:.0%} of questions")
    print(f"  when they agree:    top answer right {o['acc_when_agree']:.0%}")
    print(f"  when they disagree: top answer right {o['acc_when_disagree']:.0%}, "
          f"one of the two picks right {o['pair_hit_when_disagree']:.0%}")
