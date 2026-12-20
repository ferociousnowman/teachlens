from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

_STOP = set("""
a an and are as at be but by can do for from has have how if in into is it its of on or our so than that the their them
then there these this those to up was we what when where which while who why will with you your about after again all
also any because been before being between both each few further here just more most much must no not now only other
over own same should some such through under until very would lecture slide slides today example examples summary
introduction conclusion question questions answer answers figure table page chapter section part note notes key points
""".split())

_PHRASE = re.compile(r"\b([A-Z][a-z]+(?:[- ][A-Z][a-z]+){1,2})\b")
_TOKEN = re.compile(r"\b[A-Za-z][A-Za-z'-]{2,}\b")


def pdf_text(path: str | Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def candidate_terms(text: str, limit: int = 100) -> list[str]:
    terms: list[str] = []
    for m in _PHRASE.finditer(text):
        words = m.group(1).replace("-", " ").split()
        if not any(w.lower() in _STOP for w in words):
            terms.append(m.group(1))
    tokens = [t for t in _TOKEN.findall(text) if t.lower() not in _STOP]
    counts = Counter(t.lower() for t in tokens)
    for tok in dict.fromkeys(tokens):
        mixed = any(c.isupper() for c in tok[1:]) or "-" in tok
        if mixed or (len(tok) >= 8 and counts[tok.lower()] >= 2):
            terms.append(tok)
    seen, out = set(), []
    for t in terms:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:limit]


def slide_terms(path: str | Path, limit: int = 100) -> list[str]:
    return candidate_terms(pdf_text(path), limit)
