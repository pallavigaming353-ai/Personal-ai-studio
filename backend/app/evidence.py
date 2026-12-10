"""Evidence ledger API. No endpoint claims independent source verification."""
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .evidence_store import (
    EvidenceLedgerError, add_claim, add_source, get_source, list_claims, list_sources, update_claim,
)

router = APIRouter(prefix="/api/evidence", tags=["evidence-ledger"])


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceCreate(StrictRequest):
    source_type: str
    content: str = Field(min_length=1, max_length=100000)
    canonical_url: str | None = Field(default=None, max_length=2048)
    publisher: str | None = Field(default=None, max_length=256)
    title: str | None = Field(default=None, max_length=512)
    published_at: str | None = Field(default=None, max_length=64)
    provenance_note: str = Field(default="", max_length=2000)
    project_id: str | None = None


class ClaimCreate(StrictRequest):
    text: str = Field(min_length=1, max_length=4000)
    source_ids: list[str] = Field(default_factory=list, max_length=100)
    status: str = "UNVERIFIED"
    rationale: str = Field(default="", max_length=4000)
    project_id: str | None = None


@router.post("/sources")
def create_evidence_source(request: SourceCreate, http_request: Request):
    try:
        return add_source(**request.model_dump(), owner_id=http_request.state.astra_user['id'])
    except EvidenceLedgerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/sources")
def evidence_sources(request: Request, project_id: str | None = None):
    try:
        return {"items": list_sources(owner_id=request.state.astra_user['id'], project_id=project_id)}
    except EvidenceLedgerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/sources/{source_id}")
def evidence_source(source_id: str, request: Request):
    try:
        item = get_source(source_id, owner_id=request.state.astra_user['id'])
    except EvidenceLedgerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not item:
        raise HTTPException(status_code=404, detail="Evidence source not found")
    return item


@router.post("/claims")
def create_evidence_claim(request: ClaimCreate, http_request: Request):
    try:
        return add_claim(**request.model_dump(), owner_id=http_request.state.astra_user['id'])
    except EvidenceLedgerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class ClaimReview(StrictRequest):
    status: str
    rationale: str | None = Field(default=None, max_length=4000)


@router.patch("/claims/{claim_id}")
def review_evidence_claim(claim_id: str, request: ClaimReview, http_request: Request):
    try:
        item = update_claim(claim_id, status=request.status, rationale=request.rationale, owner_id=http_request.state.astra_user['id'])
    except EvidenceLedgerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not item:
        raise HTTPException(status_code=404, detail="Evidence claim not found")
    return item


@router.get("/claims")
def evidence_claims(request: Request, project_id: str | None = None):
    try:
        return {"items": list_claims(owner_id=request.state.astra_user['id'], project_id=project_id)}
    except EvidenceLedgerError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
