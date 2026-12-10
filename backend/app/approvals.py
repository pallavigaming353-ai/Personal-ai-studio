"""Approval workflow API. It authorizes a bound action but executes nothing."""
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .approval_store import (
    ApprovalStoreError, consume_token, create_request, decide_request,
    initialize_approval_store, revoke_token,
)

router = APIRouter(prefix="/api/approvals", tags=["approvals"])


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ApprovalCreate(StrictRequest):
    action_type: str = Field(min_length=1, max_length=128)
    target: str = Field(min_length=1, max_length=2048)
    parameters: dict
    scope: list[str] = Field(default_factory=list, max_length=50)
    estimated_cost: float | None = Field(ge=0)
    currency: str = Field(default="USD", min_length=3, max_length=3)


class ApprovalDecision(StrictRequest):
    approve: bool


class ApprovalConsume(StrictRequest):
    token: str = Field(min_length=20, max_length=256)
    action_type: str = Field(min_length=1, max_length=128)
    target: str = Field(min_length=1, max_length=2048)
    parameters: dict
    scope: list[str] = Field(default_factory=list, max_length=50)
    estimated_cost: float | None = Field(ge=0)


@router.post("")
def request_approval(request: ApprovalCreate, http_request: Request):
    try:
        return create_request(
            action_type=request.action_type, target=request.target,
            parameters=request.parameters, scope=tuple(request.scope),
            estimated_cost=request.estimated_cost, currency=request.currency,
            owner_id=http_request.state.astra_user["id"],
        )
    except ApprovalStoreError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/{request_id}/decision")
def approval_decision(request_id: str, request: ApprovalDecision, http_request: Request):
    try:
        return decide_request(request_id, approve=request.approve, owner_id=http_request.state.astra_user['id'])
    except ApprovalStoreError as exc:
        message = str(exc)
        code = 422 if "valid UUID" in message else 404 if "not found" in message.lower() else 409
        raise HTTPException(status_code=code, detail=message) from exc


@router.post("/tokens/{token_id}/revoke")
def approval_revoke(token_id: str, request: Request):
    try:
        revoked = revoke_token(token_id, owner_id=request.state.astra_user['id'])
    except ApprovalStoreError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not revoked:
        raise HTTPException(status_code=404, detail="Active approval token not found")
    return {"revoked": True, "token_id": token_id}


@router.post("/consume")
def approval_consume(request: ApprovalConsume, http_request: Request):
    try:
        return consume_token(
            raw_token=request.token, action_type=request.action_type,
            target=request.target, parameters=request.parameters,
            scope=tuple(request.scope), estimated_cost=request.estimated_cost,
            owner_id=http_request.state.astra_user['id'],
        )
    except ApprovalStoreError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
