"""Evidence-bounded research orchestration over the local evidence ledger.

This initial engine deliberately does not claim live web retrieval. It plans
queries, retrieves only locally stored source material, and returns traceable
candidate matches for human review.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .evidence_store import list_sources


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
    terms = _terms(clean)
    unique = list(dict.fromkeys(terms))
    base = [
        clean,
        f"{clean} primary sources official records",
        f"{clean} technical mechanism evidence",
        f"{clean} timeline independent corroboration",
        f"{clean} limitations competing explanations",
        f"{clean} prevention mitigation guidance",
    ]
    if len(unique) >= 2:
        base.append(" ".join(unique[:8]) + " official report")
    queries = list(dict.fromkeys(base))[:max_queries]
    return {
        "question": clean,
        "queries": queries,
        "research_dimensions": [
            "scope_and_definitions", "primary_source_records",
            "technical_mechanism", "timeline_and_corroboration",
            "contradictions_and_limitations", "impact_and_defenses",
        ],
        "retrieval_mode": "LOCAL_EVIDENCE_LEDGER_ONLY",
        "live_web_retrieval": False,
    }


def search_local_evidence(question: str, project_id: str | None = None,
                          limit: int = 20) -> list[dict[str, Any]]:
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    terms = _terms(question)
    if not terms:
        return []
    results = []
    for source in list_sources(project_id):
        haystack = " ".join(str(source.get(key) or "") for key in
                            ("title", "publisher", "canonical_url", "provenance_note"))
        # Search stored text only through the source detail endpoint's backing
        # store function; list metadata intentionally omits large content.
        from .evidence_store import get_source
        full = get_source(source["id"])
        haystack += " " + (full.get("content", "") if full else "")
        tokens = Counter(_terms(haystack))
        matched = [term for term in dict.fromkeys(terms) if tokens[term] > 0]
        if not matched:
            continue
        results.append({
            "source_id": source["id"],
            "title": source.get("title"),
            "publisher": source.get("publisher"),
            "canonical_url": source.get("canonical_url"),
            "content_sha256": source.get("content_sha256"),
            "inspection_status": "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED",
            "matched_terms": matched,
            "match_count": len(matched),
        })
    results.sort(key=lambda item: (-item["match_count"], item["source_id"]))
    return results[:limit]


def run_research(question: str, project_id: str | None = None,
                 max_queries: int = 6, limit: int = 20) -> dict[str, Any]:
    plan = plan_research(question, max_queries)
    sources = search_local_evidence(question, project_id, limit)
    return {
        **plan,
        "sources": sources,
        "source_count": len(sources),
        "research_status": "LOCAL_EVIDENCE_FOUND_REQUIRES_HUMAN_ANALYSIS" if sources
                           else "NO_LOCAL_EVIDENCE_RESEARCH_NOT_COMPLETED",
        "limitations": [
            "No live web search or URL fetching was performed.",
            "Keyword matches are discovery hints, not semantic relevance or fact verification.",
            "Stored source content and publisher identity have not been independently authenticated.",
        ],
    }
