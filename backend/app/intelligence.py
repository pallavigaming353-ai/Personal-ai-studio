"""Deterministic defensive intelligence brief built only from the local evidence ledger."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .evidence_store import list_claims
from .research import run_research

router = APIRouter(prefix="/api/intelligence", tags=["intelligence-workbench"])


class InvestigationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    project_id: str | None = None
    source_limit: int = Field(default=30, ge=1, le=100)


@router.post("/investigate")
def investigate(request: InvestigationRequest, http_request: Request):
    try:
        research = run_research(
            request.question, project_id=request.project_id,
            max_queries=6, limit=request.source_limit,
            owner_id=http_request.state.astra_user['id'],
        )
        claims = list_claims(owner_id=http_request.state.astra_user['id'], project_id=request.project_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    related_claims = [
        {
            "claim_id": claim["id"], "claim": claim["text"],
            "review_status": claim["status"], "review_rationale": claim["rationale"],
            "source_ids": claim["source_ids"],
        }
        for claim in claims
        if any(source_id in {source["source_id"] for source in research["sources"]}
               for source_id in claim["source_ids"])
    ]
    contradictions = [item for item in related_claims
                      if item["review_status"] in {"CONTRADICTED", "DISPUTED"}]
    unknowns = [item for item in related_claims
                if item["review_status"] in {"UNVERIFIED", "CONTEXT_REQUIRED", "STALE"}]
    snippets = [
        {
            "source_id": source["source_id"], "source_title": source["title"],
            "publisher": source["publisher"], "canonical_url": source["canonical_url"],
            "content_sha256": source["content_sha256"],
            "inspection_status": source["inspection_status"], **snippet,
        }
        for source in research["sources"] for snippet in source["snippets"]
    ]
    return {
        "question": request.question,
        "brief_status": "EVIDENCE_CANDIDATES_AVAILABLE_REQUIRES_ANALYST_REVIEW"
                        if snippets else "INSUFFICIENT_LOCAL_EVIDENCE",
        "known_facts": [],
        "candidate_evidence_excerpts": snippets,
        "manually_reviewed_claims": related_claims,
        "contradictions_and_disputes": contradictions,
        "unknowns_and_context_gaps": unknowns,
        "next_research_queries": research["queries"],
        "risk_flags": [
            "All retrieved content is user-supplied and unauthenticated.",
            "No live web retrieval, source identity validation, or independent corroboration was performed.",
            "Do not promote candidate excerpts into established facts without analyst review.",
        ],
        "retrieval": {
            "mode": research["retrieval_mode"],
            "live_web_retrieval": False,
            "source_count": research["source_count"],
        },
    }
