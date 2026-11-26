from stair.evaluate import load_docs, load_questions


def test_outline_tree_and_text():
    d = load_docs(("flask-guide",))["flask-guide"]
    s = d.by_path("Quickstart > Routing")
    kids = [d.sections[c].title for c in s.children]
    assert kids == ["Variable Rules", "Unique URLs / Redirection Behavior", "URL Building", "HTTP Methods"]
    assert "register_blueprint" in d.by_path("Nesting Blueprints").text
    assert all(sec.text for sec in d.sections if not sec.children)


def test_every_question_label_exists():
    docs = load_docs()
    for q in load_questions():
        docs[q["doc"]].by_path(q["path"])
