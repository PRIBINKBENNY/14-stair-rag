"""Tokenising shared by every retriever, so comparisons are fair."""
from __future__ import annotations

import re

STOP = set("""a an the and or of to in on for with by from as at is are was were be been being it its this that these
those i you he she we they my your our their me him her us them do does did doing have has had having can could
should would will shall may might must not no yes so if then than too very just only also into out up down over
under again further once here there when where why how what which who whom whose all any both each few more most
other some such own same s t don now get use using want make way one""".split())

_TOKEN = re.compile(r"[a-z0-9_]+")


def stem(w: str) -> str:
    """Tiny suffix stripper: enough to match 'templates'~'template', 'registering'~'register'."""
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: len(w) - len(suf)] + rep
    return w


def tokens(text: str) -> list[str]:
    return [stem(w) for w in _TOKEN.findall(text.lower()) if w not in STOP and len(w) > 1]
