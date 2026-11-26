"""Turn the Flask and Click documentation (reStructuredText, BSD-3) into bookmarked PDFs.

    pip download --no-deps --no-binary :all: flask==3.0.3 click==8.1.7
    tar xzf flask-3.0.3.tar.gz && tar xzf click-8.1.7.tar.gz
    python tools/build_samples.py /path/to/flask-3.0.3/docs /path/to/click-8.1.7/docs

Writes samples/flask-guide.pdf and samples/click-guide.pdf. Real manuals, real tables of
contents: exactly the kind of document STAIR is meant for.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import pymupdf

ADORN = set("=-~^\"'`#*+<>_.:")
SKIP = {"index", "api", "changes", "license", "contributing", "contrib", "make", "conf"}
FLASK_ORDER = ["installation", "quickstart", "tutorial", "templating", "testing", "errorhandling", "debugging",
               "logging", "config", "signals", "views", "lifecycle", "appcontext", "reqcontext", "blueprints",
               "extensions", "cli", "server", "shell", "patterns", "web-security", "deploying", "async-await",
               "design", "extensiondev"]

CLICK_ORDER = ["why", "quickstart", "setuptools", "parameters", "options", "arguments", "commands", "prompts",
               "documentation", "complex", "advanced", "testing", "utilities", "shell-completion", "exceptions",
               "unicode-support", "wincmd", "upgrading"]
TUTORIAL_ORDER = ["layout", "factory", "database", "views", "templates", "static", "blog", "install", "tests",
                  "deploy", "next"]


def clean_inline(s: str) -> str:
    s = re.sub(r":[\w:.-]+:`~?([^`<]*?)(?:\s*<[^>]+>)?`", r"\1", s)  # :role:`text <target>` -> text
    s = re.sub(r"`([^`<]+?)\s*<[^>]+>`_+", r"\1", s)  # `text <url>`_
    s = re.sub(r"``(.+?)``", r"\1", s)
    s = re.sub(r"\*\*(.+?)\*\*|\*(.+?)\*", lambda m: m.group(1) or m.group(2), s)
    s = re.sub(r"`([^`]+)`_?", r"\1", s)
    return s


def parse_rst(path: Path):
    """-> list of (level, title, paragraphs). Level 1 is the file title."""
    lines = path.read_text(encoding="utf-8").splitlines()
    order: list[str] = []
    out: list[list] = []
    i = 0
    buf: list[str] = []
    in_code = False

    def flush():
        if out and buf:
            text = "\n".join(buf).strip()
            if text:
                out[-1][2].extend(p.strip() for p in re.split(r"\n\s*\n", text) if p.strip())
        buf.clear()

    while i < len(lines):
        ln = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        over = i + 2 < len(lines) and set(ln.strip()) <= ADORN and ln.strip() and lines[i + 2].strip() == ln.strip()
        if over:  # overline + title + underline
            title, ch = nxt.strip(), "o" + ln.strip()[0]
            i += 3
        elif ln.strip() and nxt.strip() and set(nxt.strip()) <= ADORN and len(nxt.strip()) >= max(3, len(ln.strip()) - 1) \
                and len(set(nxt.strip())) == 1 and not ln.startswith(" "):
            title, ch = ln.strip(), nxt.strip()[0]
            i += 2
        else:
            title = None
        if title is not None and title.lstrip().startswith("#"):
            title = None  # an adorned comment inside a code sample, not a heading
        if title is not None:
            flush()
            in_code = False
            if ch not in order:
                order.append(ch)
            out.append([order.index(ch) + 1, clean_inline(title), []])
            continue
        s = ln.rstrip()
        if re.match(r"\s*\.\. (code-block|sourcecode|code)::", s) or s.endswith("::") and not s.strip().startswith(".."):
            in_code = True
            if not s.strip().startswith(".."):
                buf.append(clean_inline(s[:-1] + ":" if s.endswith("::") else s))
            i += 1
            continue
        if re.match(r"\s*\.\. ", s) and not in_code:  # other directives / comments / targets
            i += 1
            continue
        if in_code and s and not s.startswith((" ", "\t")):
            in_code = False
        buf.append(("CODE " + s.strip()) if in_code and s.strip() else clean_inline(s))
        i += 1
    flush()
    return out


def collect(docs: Path, order: list[str] | None):
    files = []
    for p in sorted(docs.rglob("*.rst")):
        rel = p.relative_to(docs).with_suffix("")
        if rel.name in SKIP or rel.parts[0] in SKIP:
            continue
        files.append(rel)
    if order:
        rank = {n: k for k, n in enumerate(order)}
        sub = {n: k for k, n in enumerate(TUTORIAL_ORDER)}
        files.sort(key=lambda r: (rank.get(r.parts[0], 99), 0 if r.name == "index" else 1, sub.get(r.name, 50), str(r)))
    return files


def build(docs: Path, title: str, out: Path, order=None):
    chapters = []  # (part or None, sections)
    for rel in collect(docs, order):
        secs = parse_rst(docs / rel.with_suffix(".rst"))
        secs = [s for s in secs if s[1] and (s[2] or s[0] == 1)]
        if not secs:
            continue
        part = rel.parts[0] if len(rel.parts) > 1 else None
        chapters.append((part, secs))
    # HTML with ids so we can recover heading positions for the outline
    parts_html, toc_plan, nid = [], [], 0
    current_part = None
    for part, secs in chapters:
        if part and part != current_part:
            nid += 1
            pt = {"tutorial": "Tutorial", "patterns": "Patterns for Flask", "deploying": "Deploying to Production"}.get(part, part.title())
            parts_html.append(f'<h1 id="h{nid}" class="part">{html.escape(pt)}</h1>')
            toc_plan.append((1, pt, f"h{nid}"))
        current_part = part
        base = 2 if part else 1
        for lvl, t, paras in secs:
            nid += 1
            L = min(base + lvl - 1, 4)
            tag = f"h{min(L, 4)}"
            parts_html.append(f'<{tag} id="h{nid}">{html.escape(t)}</{tag}>')
            toc_plan.append((L, t, f"h{nid}"))
            for p in paras:
                if p.startswith("CODE "):
                    code = "\n".join(x[5:] if x.startswith("CODE ") else x for x in p.split("\n"))
                    parts_html.append(f"<pre>{html.escape(code)}</pre>")
                elif re.match(r"^[*-] ", p):
                    items = re.split(r"\n[*-] ", p[2:])
                    parts_html.append("<ul>" + "".join(f"<li>{html.escape(' '.join(x.split()))}</li>" for x in items) + "</ul>")
                else:
                    parts_html.append(f"<p>{html.escape(' '.join(p.split()))}</p>")
    css = """
    body {font-family: sans-serif; font-size: 10.5pt; line-height: 1.35;}
    h1 {font-size: 20pt; color: #1d3557; margin-top: 18pt;} h1.part {font-size: 24pt; color: #e63946;}
    h2 {font-size: 15pt; color: #1d3557; margin-top: 14pt;} h3 {font-size: 12.5pt; color: #264653;}
    h4 {font-size: 11pt; color: #264653;} pre {font-family: monospace; font-size: 8.5pt; background: #f1f3f5;}
    """
    body = f'<h1 class="part">{html.escape(title)}</h1>' + "".join(parts_html)
    story = pymupdf.Story(html=body, user_css=css)
    pos, page_no = {}, [0]

    def rec(p):
        if p.id and p.heading and p.open_close & 1 and p.id not in pos:
            pos[p.id] = (page_no[0], p.rect[1])

    writer = pymupdf.DocumentWriter(str(out))
    page_rect, where = pymupdf.paper_rect("a4"), pymupdf.paper_rect("a4") + (54, 54, -54, -54)
    more = True
    while more:
        page_no[0] += 1
        dev = writer.begin_page(page_rect)
        more, _ = story.place(where)
        story.element_positions(rec)
        story.draw(dev)
        writer.end_page()
    writer.close()
    doc = pymupdf.open(str(out))
    toc, last = [], 0
    for L, t, hid in toc_plan:
        if hid not in pos:
            continue
        L = min(L, last + 1)  # outline levels may only step down by one
        toc.append([L, t, pos[hid][0], {"kind": pymupdf.LINK_GOTO, "page": pos[hid][0] - 1, "to": pymupdf.Point(54, pos[hid][1]), "zoom": 0}])
        last = L
    doc.set_toc(toc)
    doc.set_metadata({"title": title, "subject": "Built from the project's BSD-3 documentation for 14-stair-rag"})
    doc.save(str(out) + ".tmp", garbage=3, deflate=True)
    doc.close()
    Path(str(out) + ".tmp").replace(out)
    print(f"{out}: {len(toc)} outline entries")


if __name__ == "__main__":
    flask_docs, click_docs = Path(sys.argv[1]), Path(sys.argv[2])
    Path("samples").mkdir(exist_ok=True)
    build(flask_docs, "The Flask Guide", Path("samples/flask-guide.pdf"), FLASK_ORDER)
    build(click_docs, "The Click Guide", Path("samples/click-guide.pdf"), CLICK_ORDER)
