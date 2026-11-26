from stair.baselines import BM25
from stair.evaluate import evaluate, load_docs, load_questions


def test_bm25_finds_exact_topic():
    d = load_docs(("click-guide",))["click-guide"]
    top = BM25(d).search("progress bar", k=1)[0]
    assert d.sections[top].title == "Showing Progress Bars"


def test_bm25_baseline_level():
    r = evaluate(BM25, load_docs(), load_questions())
    assert 0.45 < r.recall1 < 0.65 and r.recall5 > 0.75


def test_struct_bm25_uses_ancestors():
    from stair.baselines import StructBM25

    d = load_docs(("flask-guide",))["flask-guide"]
    m = StructBM25(d)
    # a generic subsection title ("Running") is disambiguated by its parent chapter
    top = m.search("run the app with gunicorn workers", k=1)[0]
    assert d.sections[top].path_str == "Deploying to Production > Gunicorn > Running"
