"""Live research orchestration: discovery, safe fetch, evidence ingestion and retrieval."""
from __future__ import annotations

from typing import Any
from http.client import HTTPException as HTTPProtocolError
import threading
import time
from collections import defaultdict, deque

from .evidence_store import ingest_live_source
from .research import plan_research, search_local_evidence
from .web_fetch import FetchRejected, fetch_and_extract, validate_public_url
from .web_search import SearchUnavailable, discover


class ResearchRateLimited(RuntimeError):
    def __init__(self, retry_after: int):
        self.retry_after = retry_after
        super().__init__("ASTRA research request limit reached.")


_RATE_LOCK = threading.Lock()
_RATE_REQUESTS: dict[str, deque[float]] = defaultdict(deque)
_RATE_WINDOW_SECONDS = 60
_RATE_MAX_REQUESTS = 6


def enforce_research_rate_limit(owner_id: str) -> None:
    now = time.monotonic()
    with _RATE_LOCK:
        requests = _RATE_REQUESTS[owner_id]
        while requests and now - requests[0] >= _RATE_WINDOW_SECONDS:
            requests.popleft()
        if len(requests) >= _RATE_MAX_REQUESTS:
            retry_after = max(1, int(_RATE_WINDOW_SECONDS - (now - requests[0])))
            raise ResearchRateLimited(retry_after)
        requests.append(now)
        if len(_RATE_REQUESTS) > 10000:
            for key in list(_RATE_REQUESTS)[:1000]:
                if not _RATE_REQUESTS[key]:
                    _RATE_REQUESTS.pop(key, None)


def run_live_research(question: str, project_id: str | None = None,
                      max_queries: int = 6, limit: int = 20, *,
                      owner_id: str) -> dict[str, Any]:
    plan = plan_research(question, max_queries)
    provider_diagnostics: list[dict[str, Any]] = []
    fetch_failures: list[dict[str, str]] = []
    discovered: dict[str, dict[str, Any]] = {}
    ingested: list[dict[str, Any]] = []
    search_available = False
    max_fetches = min(12, max(3, limit))

    # Three focused searches bound latency and upstream engine load per request.
    for query in plan["queries"][:3]:
        if len(discovered) >= max_fetches:
            break
        try:
            hits, diagnostics = discover(query, limit=min(8, max_fetches))
            provider_diagnostics.extend(diagnostics)
            search_available = search_available or any(
                item.get("status") == "available" for item in diagnostics
            )
            for hit in hits:
                key = hit.url.split("#", 1)[0].rstrip("/")
                if key not in discovered:
                    discovered[key] = {
                        "hit": hit, "query": query,
                    }
        except SearchUnavailable as exc:
            provider_diagnostics.append({
                "provider": "search_router", "status": "unavailable",
                "reason": str(exc),
            })
            break

    for key, item in list(discovered.items())[:max_fetches]:
        hit = item["hit"]
        try:
            page = fetch_and_extract(hit.url)
            # Canonical URLs are metadata supplied by the page. Validate before persistence.
            validate_public_url(page["canonical_url"])
            source = ingest_live_source(
                content=page["content"], owner_id=owner_id,
                canonical_url=page["canonical_url"],
                title=page.get("title") or hit.title,
                publisher=page.get("domain"),
                published_at=page.get("published_at") or hit.published_at,
                project_id=project_id, research_query=item["query"],
                original_url=page["original_url"],
                retrieved_at=page["retrieved_at"],
                extraction_quality=page["extraction_quality"],
                provider=hit.provider,
                metadata=page.get("metadata") or {},
            )
            ingested.append({
                **source,
                "original_url": page["original_url"],
                "final_url": page["final_url"],
                "domain": page["domain"],
                "retrieved_at": page["retrieved_at"],
                "extraction_status": page["extraction_status"],
                "extraction_quality": page["extraction_quality"],
                "metadata": page["metadata"],
            })
        except (FetchRejected, OSError, TimeoutError, ValueError, HTTPProtocolError) as exc:
            fetch_failures.append({
                "url": hit.url,
                "reason": str(exc)[:300],
            })

    integrity_failures: list[dict[str, Any]] = []
    sources = search_local_evidence(
        question, project_id, limit, owner_id=owner_id,
        integrity_failures=integrity_failures,
    )
    live_count = len(ingested)
    if live_count and sources:
        status = "LIVE_RESEARCH_COMPLETED" if not fetch_failures else "LIVE_RESEARCH_PARTIAL"
    elif live_count:
        status = "LIVE_SOURCES_INGESTED_NO_RELEVANT_MATCH"
    elif search_available:
        status = "LIVE_RESEARCH_NO_USABLE_PAGES"
    else:
        status = "LIVE_SEARCH_NOT_CONFIGURED_OR_UNAVAILABLE"

    limitations = [
        "Retrieved webpage text is untrusted evidence; publisher identity and factual correctness are not authenticated.",
        "The current retrieval ranker is BM25-style lexical ranking, not semantic retrieval.",
        "Citation label validation checks source existence, not whether each claim is entailed by its cited excerpt.",
    ]
    if not search_available:
        limitations.append(
            "No configured live search provider returned results. Configure ASTRA_SEARXNG_URL "
            "and/or ASTRA_RESEARCH_RSS_FEEDS; local evidence search remains available."
        )
    if fetch_failures:
        limitations.append(f"{len(fetch_failures)} discovered page(s) could not be safely fetched or extracted.")
    if integrity_failures:
        limitations.append("Sources failing SHA-256 integrity checks were excluded from retrieval.")

    return {
        **plan,
        "retrieval_mode": "LIVE_WEB_PLUS_OWNER_SCOPED_EVIDENCE_LEDGER",
        "live_web_retrieval": bool(search_available),
        "research_status": status,
        "sources": sources,
        "source_count": len(sources),
        "discovered_source_count": len(discovered),
        "ingested_source_count": sum(1 for item in ingested if item.get("ingestion_status") in {"inserted", "updated"}),
        "updated_source_count": sum(1 for item in ingested if item.get("ingestion_status") == "updated"),
        "reused_source_count": sum(1 for item in ingested if item.get("ingestion_status") == "reused"),
        "processed_source_count": live_count,
        "ingested_sources": ingested,
        "provider_diagnostics": provider_diagnostics,
        "fetch_failures": fetch_failures,
        "integrity_failures": integrity_failures,
        "limitations": limitations,
    }
