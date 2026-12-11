"""Evidence-bounded research orchestration over the local evidence ledger."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

from .evidence_store import list_sources, get_source

STOPWORDS = {
    "about", "after", "again", "against", "also", "and", "are", "because",
    "been", "before", "being", "between", "could", "does", "from", "have",
    "into", "more", "most", "other", "over", "same", "some", "such", "than",
    "that", "their", "them", "there", "these", "they", "this", "those",
    "through", "under", "using", "what", "when", "where", "which", "while",
    "with", "would", "your", "the", "for", "you", "was", "were", "will",
    "shall", "should", "can", "may", "not", "but", "how", "why", "who",
}


def _terms(text: str) -> list[str]:
    words = re.findall(r"[\w'-]{2,}", text.lower(), flags=re.UNICODE)
    return [word for word in words if word not in STOPWORDS]


def plan_research(question: str, max_queries: int = 6) -> dict[str, Any]:
    clean = question.strip()
    if not clean or len(clean) > 4000:
        raise ValueError("Research question must contain 1 to 4000 characters")
    if not 1 <= max_queries <= 12:
        raise ValueError("max_queries must be between 1 and 12")
    unique = list(dict.fromkeys(_terms(clean)))
    base = [
        clean, f"{clean} primary sources official records",
        f"{clean} technical mechanism evidence",
        f"{clean} timeline independent corroboration",
        f"{clean} limitations competing explanations",
        f"{clean} prevention mitigation guidance",
    ]
    if len(unique) >= 2:
        base.append(" ".join(unique[:8]) + " official report")
    return {
        "question": clean, "queries": list(dict.fromkeys(base))[:max_queries],
        "research_dimensions": [
            "scope_and_definitions", "primary_source_records", "technical_mechanism",
            "timeline_and_corroboration", "contradictions_and_limitations", "impact_and_defenses",
        ],
        "retrieval_mode": "LOCAL_EVIDENCE_LEDGER_ONLY", "live_web_retrieval": False,
    }


def _snippets(content: str, terms: list[str], max_snippets: int = 3) -> list[dict[str, Any]]:
    candidates = []
    for match in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", content):
        sentence = match.group(0).strip()
        found = list(dict.fromkeys(term for term in terms if term in sentence.lower()))
        if found and sentence:
            candidates.append({"text": sentence[:600], "start_offset": match.start(),
                               "end_offset": min(match.end(), match.start() + 600),
                               "matched_terms": found})
    candidates.sort(key=lambda item: (-len(item["matched_terms"]), item["start_offset"]))
    return candidates[:max_snippets]


def search_local_evidence(question: str, project_id: str | None = None,
                          limit: int = 20, *, owner_id: str,
                          integrity_failures: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    terms = list(dict.fromkeys(_terms(question)))
    if not terms:
        return []
    records = []
    for source in list_sources(owner_id=owner_id, project_id=project_id):
        full = get_source(source["id"], owner_id=owner_id)
        content = (full or {}).get("content", "")
        expected_digest = source.get("content_sha256")
        actual_digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if not expected_digest or actual_digest != expected_digest:
            if integrity_failures is not None:
                integrity_failures.append({
                    "source_id": source["id"],
                    "title": source.get("title"),
                    "status": "MISSING_CONTENT_HASH" if not expected_digest else "CONTENT_HASH_MISMATCH",
                    "expected_sha256": expected_digest,
                    "actual_sha256": actual_digest,
                    "action": "Excluded from retrieval; inspect the stored source before reuse.",
                })
            continue
        haystack = " ".join(str(source.get(key) or "") for key in
                            ("title", "publisher", "canonical_url", "provenance_note")) + " " + content
        tokens = Counter(_terms(haystack))
        matched = [term for term in terms if tokens[term] > 0]
        if not matched:
            continue
        doc_len = max(1, sum(tokens.values()))
        records.append({"source": source, "content": content, "tokens": tokens,
                        "matched": matched, "doc_len": doc_len})
    if not records:
        return []
    avg_len = sum(item["doc_len"] for item in records) / len(records)
    ranked = []
    for item in records:
        score = 0.0
        for term in terms:
            tf = item["tokens"][term]
            if not tf:
                continue
            df = sum(1 for doc in records if doc["tokens"][term])
            idf = math.log(1 + (len(records) - df + 0.5) / (df + 0.5))
            denom = tf + 1.2 * (1 - 0.75 + 0.75 * item["doc_len"] / avg_len)
            score += idf * (tf * 2.2 / denom)
        source = item["source"]
        ranked.append({
            "source_id": source["id"], "title": source.get("title"),
            "publisher": source.get("publisher"), "canonical_url": source.get("canonical_url"),
            "content_sha256": source.get("content_sha256"),
            "inspection_status": "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED",
            "matched_terms": item["matched"], "match_count": len(item["matched"]),
            "retrieval_score": round(score, 6),
            "snippets": _snippets(item["content"], item["matched"]),
        })
    ranked.sort(key=lambda row: (-row["retrieval_score"], row["source_id"]))
    return ranked[:limit]


def run_research(question: str, project_id: str | None = None,
                 max_queries: int = 6, limit: int = 20, *, owner_id: str) -> dict[str, Any]:
    plan = plan_research(question, max_queries)
    integrity_failures: list[dict[str, Any]] = []
    sources = search_local_evidence(
        question, project_id, limit, owner_id=owner_id,
        integrity_failures=integrity_failures,
    )
    return {
        **plan, "sources": sources, "source_count": len(sources),
        "integrity_failures": integrity_failures,
        "research_status": "LOCAL_EVIDENCE_FOUND_REQUIRES_HUMAN_ANALYSIS" if sources
                           else "NO_LOCAL_EVIDENCE_RESEARCH_NOT_COMPLETED",
        "limitations": [
            "No live web search or URL fetching was performed.",
            "BM25-style lexical ranking and snippets are discovery aids, not semantic relevance or fact verification.",
            "Stored source content and publisher identity have not been independently authenticated.",
            "A snippet is an excerpt of user-supplied stored text; it is not independent corroboration.",
        ],
    }
