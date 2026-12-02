#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Report the CAIS body page count.

CAIS research papers are limited to 9 pages; references and appendices are
excluded. This locates the References heading and the appendix marker so the
body count is reported against the limit that actually applies.

Also fails on unresolved cross-references, which otherwise reach a reviewer as
literal "??" in the text.
"""

from __future__ import annotations

import sys
from pathlib import Path

import fitz

BODY_PAGE_LIMIT = 9


def first_page_matching(doc: fitz.Document, needles: tuple[str, ...]) -> int | None:
    for index, page in enumerate(doc):
        text = page.get_text()
        for needle in needles:
            # Match a heading occurrence on its own line, not an in-text mention.
            # acmart sets section headings in caps, so compare case-insensitively.
            if any(line.strip().casefold() == needle.casefold()
                   for line in text.splitlines()):
                return index
    return None


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: check_pages.py <pdf>", file=sys.stderr)
        return 2

    path = Path(argv[1])
    if not path.exists():
        print(f"missing pdf: {path}", file=sys.stderr)
        return 2

    doc = fitz.open(path)
    total = len(doc)

    references_page = first_page_matching(doc, ("References",))
    appendix_page = first_page_matching(
        doc, ("A Supplementary Material", "Supplementary Material")
    )

    candidates = [p for p in (references_page, appendix_page) if p is not None]
    body = min(candidates) if candidates else total

    unresolved = [i + 1 for i, page in enumerate(doc) if "??" in page.get_text()]

    print(f"total pages : {total}")
    print(f"body pages  : {body} (limit {BODY_PAGE_LIMIT})")
    if references_page is not None:
        print(f"references  : starts on page {references_page + 1}")
    if appendix_page is not None:
        print(f"appendix    : starts on page {appendix_page + 1}")

    failed = False
    if body > BODY_PAGE_LIMIT:
        print(f"FAIL: body exceeds the {BODY_PAGE_LIMIT}-page limit by {body - BODY_PAGE_LIMIT}")
        failed = True
    if unresolved:
        print(f"FAIL: unresolved references (??) on pages {unresolved}")
        failed = True

    if not failed:
        print("OK")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
