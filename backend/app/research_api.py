"""API for query planning and local evidence discovery."""
import logging

import psycopg
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .research import run_research
from .research_live import ResearchRateLimited, enforce_research_rate_limit

router = APIRouter(prefix="/api/research", tags=["deep-research"])


class ResearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000)
    project_id: str | None = None
    max_queries: int = Field(default=6, ge=1, le=12)
    limit: int = Field(default=20, ge=1, le=100)


@router.post("/run")
def research(request: ResearchRequest, http_request: Request):
    owner_id = http_request.state.astra_user["id"]
    try:
        enforce_research_rate_limit(owner_id)
        return run_research(
            request.question, request.project_id, request.max_queries, request.limit,
            owner_id=owner_id,
        )
    except ResearchRateLimited as exc:
        raise HTTPException(
            status_code=429, detail="Research request limit reached. Retry shortly.",
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RuntimeError, psycopg.Error) as exc:
        # Database and provider internals are logged server-side; do not expose them.
        logging.getLogger(__name__).exception("ASTRA research execution failed")
        raise HTTPException(status_code=503, detail="Live research is temporarily unavailable. Check service configuration and storage health.") from exc
