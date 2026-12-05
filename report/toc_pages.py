"""Read heading page numbers from a rendered PDF so build_final.py can write a filled table of contents.

    python build_final.py --out draft.docx
    soffice --headless --convert-to pdf draft.docx
    python toc_pages.py draft.docx draft.pdf toc.json
    python build_final.py --toc toc.json          # repeat once if the page numbers moved

Word users can instead right-click the table of contents and choose Update Field.
"""
from __future__ import annotations

import json
import re
import sys

import pypdf
from docx import Document


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


def main(docx_path: str, pdf_path: str, out: str) -> None:
    heads = [(int(p.style.name[-1]), p.text.strip()) for p in Document(docx_path).paragraphs
             if p.style.name in ("Heading 1", "Heading 2") and p.text.strip() and p.text.strip() != "Abstract"]
    pages = [norm(pg.extract_text() or "") for pg in pypdf.PdfReader(pdf_path).pages]
    start = next(i for i, t in enumerate(pages) if "table of contents" in t) + 1
    while start < len(pages) and sum(norm(h[1])[:40] in pages[start] for h in heads) >= 6:
        start += 1  # continuation pages of the table of contents list many headings
    entries, cur = [], start
    for lvl, text in heads:
        key = norm(text)[:60]
        for i in range(cur, len(pages)):
            if key in pages[i]:
                cur = i
                break
        entries.append([lvl, text, str(cur + 1)])
    json.dump(entries, open(out, "w"), indent=0)
    print(f"{len(entries)} headings -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
