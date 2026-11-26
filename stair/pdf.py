"""Read a bookmarked PDF into a tree of sections.

Each outline entry becomes a Section whose text runs from its heading to the next outline entry,
in reading order. The TOC path ("Quickstart > Routing > Variable Rules") is the section's identity:
that is the idea STAIR builds on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


@dataclass
class Section:
    sid: int
    level: int
    title: str
    page: int
    path: tuple[str, ...]
    text: str = ""
    parent: int | None = None
    children: list[int] = field(default_factory=list)

    @property
    def path_str(self) -> str:
        return " > ".join(self.path)


@dataclass
class Document:
    name: str
    sections: list[Section]

    def roots(self) -> list[int]:
        return [s.sid for s in self.sections if s.parent is None]

    def by_path(self, path: str) -> Section:
        want = [p.strip().lower() for p in path.split(">")]
        for s in self.sections:
            got = [p.lower() for p in s.path]
            if got[-len(want):] == want:
                return s
        raise KeyError(path)

    def subtree_text(self, sid: int) -> str:
        s = self.sections[sid]
        return " ".join([s.text] + [self.subtree_text(c) for c in s.children])


def _heading_y(page: pymupdf.Page, title: str) -> float:
    hits = page.search_for(title[:60])
    return hits[0].y0 if hits else 0.0


def load_pdf(path: str | Path) -> Document:
    path = Path(path)
    doc = pymupdf.open(str(path))
    toc = doc.get_toc(simple=False)
    if not toc:
        raise ValueError(f"{path.name} has no bookmarks/outline; STAIR needs a table of contents")
    # anchor = (page index, y) of each heading; prefer the destination stored in the outline
    anchors = []
    for lvl, title, page, *rest in toc:
        dest = rest[0] if rest else {}
        y = dest.get("to").y if isinstance(dest, dict) and dest.get("to") is not None else None
        p = max(page - 1, 0)
        if y is None or y <= 0:
            y = _heading_y(doc[p], title)
        anchors.append((p, float(y)))
    # pull text blocks in reading order with their positions
    blocks = []
    for pno in range(doc.page_count):
        for b in doc[pno].get_text("blocks", sort=True):
            if b[6] == 0 and b[4].strip():
                blocks.append((pno, b[1], " ".join(b[4].split())))
    sections: list[Section] = []
    stack: list[int] = []
    for i, (lvl, title, page, *_) in enumerate(toc):
        while stack and sections[stack[-1]].level >= lvl:
            stack.pop()
        parent = stack[-1] if stack else None
        path_t = (sections[parent].path if parent is not None else ()) + (title.strip(),)
        s = Section(i, lvl, title.strip(), page, path_t, parent=parent)
        sections.append(s)
        if parent is not None:
            sections[parent].children.append(i)
        stack.append(i)
    # assign each block to the last anchor at or before it
    j = 0
    texts: list[list[str]] = [[] for _ in sections]
    order = sorted(range(len(anchors)), key=lambda k: (anchors[k][0], anchors[k][1], k))
    ranked = [(anchors[k], k) for k in order]
    for pno, y, t in blocks:
        while j + 1 < len(ranked) and ranked[j + 1][0] <= (pno, y + 1.0):
            j += 1
        if ranked[j][0] <= (pno, y + 1.0):
            texts[ranked[j][1]].append(t)
    for s, t in zip(sections, texts):
        body = " ".join(t)
        if body.startswith(s.title):
            body = body[len(s.title):].strip()
        s.text = body
    return Document(path.stem, sections)
