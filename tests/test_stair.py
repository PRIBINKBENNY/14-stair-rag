from stair.evaluate import load_docs
from stair.practice import practice_questions
from stair.stair import DSILite, StairLite


def test_practice_questions_never_use_the_test_set():
    import inspect

    import stair.practice as p
    assert "questions.jsonl" not in inspect.getsource(p).split('"""')[2]  # only mentioned in the docstring


def test_navigation_walks_down_the_outline():
    d = load_docs(("click-guide",))["click-guide"]
    m = StairLite(d, practice=practice_questions(d))
    sid, score, trail = m.navigate("show a progress bar while looping", k=1)[0]
    assert d.sections[sid].title == "Showing Progress Bars"
    # every decision moves to a child of the previous node (or stops)
    for (a, _), (b, _) in zip(trail, trail[1:]):
        assert d.sections[b].parent == a or a == b
    assert score <= 0


def test_structure_beats_flat_ids_on_a_deep_outline():
    """Flask's outline is 4 levels / 361 entries: there, TOC-path ids should pick the chapter better."""
    from stair.evaluate import evaluate, load_questions

    docs = load_docs(("flask-guide",))
    qs = [q for q in load_questions() if q["doc"] == "flask-guide"]
    s, f = evaluate(StairLite, docs, qs), evaluate(DSILite, docs, qs)
    assert s.chapter1 > f.chapter1 + 0.05 and s.recall5 >= f.recall5


def test_ask_cli_explains_its_answer(tmp_path, monkeypatch, capsys):
    import stair.ask as ask
    from stair.evaluate import ROOT

    monkeypatch.setattr(ask, "CACHE", tmp_path)
    ask.main([str(ROOT / "samples" / "click-guide.pdf"), "show a progress bar while I process files"])
    out = capsys.readouterr().out
    assert "Navigation:" in out and "Showing Progress Bars" in out and "Both agree" in out
    assert list(tmp_path.glob("*.pkl"))  # model cached for the next question
