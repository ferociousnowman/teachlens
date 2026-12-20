from __future__ import annotations

import math
import re
from collections import Counter

from backend.app.contracts import ChunksFile


STOP = set("""a an and are as at be by can did do does for from how i in is it its me of on or our the their this those to was we were what when where which who why will with you your about after before lecture instructor say says said explain tell please moment""".split())
ALIASES = {"formula": "equation", "equations": "equation", "formulas": "equation",
           "pointed": "point", "points": "point", "pointing": "point",
           "windows": "window", "resistances": "resistance"}


def tokens(text: str) -> list[str]:
    out = []
    for token in re.findall(r"[^\W_]+", text.lower(), re.UNICODE):
        token = ALIASES.get(token, token)
        if len(token) > 2 and token not in STOP:
            out.append(token)
    return out


def retrieve(chunks_doc: dict, question: str, at_time: float | None = None,
             limit: int = 3) -> list[dict]:
    chunks = ChunksFile.model_validate(chunks_doc).chunks
    query = set(tokens(question))
    if not query or not chunks:
        return []
    docs = [Counter(tokens(c.text)) for c in chunks]
    avg_length = sum(sum(doc.values()) for doc in docs) / len(docs) or 1
    df = Counter(token for doc in docs for token in doc)
    scores = []
    for chunk, doc in zip(chunks, docs):
        matched = query.intersection(doc)
        coverage = len(matched) / len(query)
        if not matched:
            continue
        lexical = sum(math.log(1 + (len(chunks) + .5) / (df[token] + .5))
                      * (1 + math.log1p(doc[token])) for token in matched)
        lexical /= 1 + .35 * (sum(doc.values()) / avg_length)
        nearby = at_time is not None and chunk.start - 5 <= at_time <= chunk.end + 5
        scores.append((coverage, lexical + (0.35 if nearby else 0), chunk))
    scores.sort(key=lambda row: (row[0], row[1]), reverse=True)
    if limit >= len(chunks):
        matched_ids = {row[2].chunk_id for row in scores}
        scores.extend((0.0, 0.0, chunk) for chunk in chunks if chunk.chunk_id not in matched_ids)
    return [{"chunk": chunk.model_dump(), "coverage": coverage, "score": round(score, 4)}
            for coverage, score, chunk in scores[:limit]]


def supported(results: list[dict], question: str) -> bool:
    if not results:
        return False
    query = set(tokens(question))
    coverage = results[0]["coverage"]
    # One missing term in a longer question is acceptable. Half-matched topics
    # such as "heat pumps" must not be answered from an unrelated heat lecture.
    return coverage >= (1 if len(query) <= 2 else .66)


def extractive_answer(results: list[dict], question: str) -> tuple[str, list[dict]]:
    if not supported(results, question):
        return "The lecture does not provide enough evidence to answer that question.", []
    query = set(tokens(question))
    candidates = []
    q = question.lower().strip()
    definition = q.startswith(("what is", "what are", "define", "what does"))
    procedure = q.startswith("how")
    specific_terms = query - {"equation", "form", "general", "type", "kind"}
    for hit in results:
        chunk = hit["chunk"]
        evidence = ([{**s, "kind": "speech", "frame_id": None} for s in chunk.get("source_segments", [])]
                    + [{**e, "kind": "event"} for e in chunk.get("source_events", [])]
                    + [{**v, "kind": "visual"} for v in chunk.get("source_visuals", [])])
        if not evidence:
            evidence = [{"text": chunk["text"], "start": chunk["start"], "end": chunk["end"],
                         "frame_id": (chunk.get("frame_ids") or [None])[0], "kind": "speech"}]
        for item in evidence:
            text = item["text"].strip()
            if not text:
                continue
            overlap = len(query.intersection(tokens(text)))
            score = float(overlap)
            lower = text.lower()
            if definition:
                if specific_terms and not specific_terms.intersection(tokens(text)):
                    continue
                if re.search(r"\b(means|defined|having|degree|algebraic|standard form)\b", lower) and "?" not in text:
                    score += 4
                elif re.search(r"\b(is|are)\b", lower) and "?" not in text:
                    score += 1
                else:
                    score -= 3
            if procedure:
                if re.search(r"\b(transpos\w*|subtract\w*|divid\w*|multip\w*|move\w*)\b", lower):
                    score += 4
                elif re.search(r"\b(rules?|plus|minus)\b", lower):
                    score += 1
                elif re.search(r"\b(first|then|step|solve)\b", lower):
                    score += 1
                if "?" in text:
                    score -= 1
            if "equation" in q and item["kind"] == "visual":
                score += 1
            if "point" in q and item["kind"] == "event":
                score += 1
            if re.search(r"\b(will (?:be learning|learn)|we will see|let's start|what is a|what is the|how do we solve|let's see)\b", lower):
                score -= 4
            candidates.append((score, overlap, text, item))
    candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
    picked = []
    for row in candidates:
        if procedure and picked and abs(row[3]["start"] - picked[0][3]["start"]) > 35:
            continue
        if row[0] > 0 and (row[1] > 0 or procedure) and row[2] not in [p[2] for p in picked]:
            picked.append(row)
        if len(picked) == (1 if definition else 2):
            break
    if not picked:
        return "The lecture does not provide enough evidence to answer that question.", []
    answer = "From the lecture: " + " ".join(row[2] for row in picked)
    citations = [{"start": row[3]["start"], "end": row[3]["end"], "excerpt": row[2][:300],
                  "frame_id": row[3].get("frame_id")} for row in picked]
    return answer, citations
