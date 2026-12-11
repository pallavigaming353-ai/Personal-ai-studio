# ASTRA Evidence-Grounded Answer API

## Purpose

The evidence-grounded answer endpoint creates a model-assisted answer draft using excerpts retrieved from the authenticated user's ASTRA evidence ledger. It is designed to reduce unsupported certainty and make provenance visible.

It does **not** independently verify facts, authenticate publishers, browse the live web, or prove that a cited excerpt entails a claim.

## Endpoint

`POST /api/research/answer`

Authentication: the normal ASTRA Clerk bearer token is required by the API authentication middleware.

Request body:

```json
{
  "question": "What does the supplied advisory say about the payment request?",
  "project_id": null,
  "source_limit": 12,
  "model": null
}
```

- `question`: required, 1–4000 characters.
- `project_id`: optional ASTRA project UUID; retrieval and claim lookup remain owner-scoped.
- `source_limit`: optional, 1–50, default 12.
- `model`: optional server-approved model selector; provider configuration still controls what is allowed.

## Response contract

The endpoint returns:

- `answer`: evidence-bounded model draft. Factual sentences are instructed to cite retrieved labels such as `[S1]`.
- `status`: one of:
  - `INSUFFICIENT_LOCAL_EVIDENCE` — no matching local source was found; the model is not called.
  - `EVIDENCE_INTEGRITY_CHECK_FAILED` — matching source content failed its stored SHA-256 integrity check and was excluded; the model is not called.
  - `EVIDENCE_AVAILABLE_MODEL_UNAVAILABLE` — sources were retrieved, but the configured model could not generate a synthesis; excerpts are returned without a generated answer.
  - `EVIDENCE_BOUNDED_DRAFT_REQUIRES_HUMAN_REVIEW` — draft created using retrieved local excerpts.
  - `INVALID_CITATION_REFERENCES_REVIEW_REQUIRED` — the model used a citation label that was not in the retrieved source set; the invalid marker is removed.
- `citation_validation`: checks whether citation labels exist in the retrieved source set. It does not validate factual entailment.
- `sources`: source IDs, labels, metadata, content hashes, inspection status and the exact retrieved excerpts with offsets.
- `integrity_failures`: sources excluded because a stored content hash was missing or did not match the current content.
- `human_reviewed_claims`: linked claims and their explicit human-review workflow statuses.
- `contradictions_and_disputes`: linked claims explicitly marked `CONTRADICTED` or `DISPUTED` by a human reviewer.
- `candidate_discrepancies`: conservative cross-source numeric or negation-polarity differences that may warrant review. These are not automatic contradiction findings.
- `unknowns_and_context_gaps`: linked claims marked `UNVERIFIED`, `CONTEXT_REQUIRED` or `STALE`.
- `limitations`: retrieval and verification boundaries.

## Evidence and trust semantics

1. Source content is treated as untrusted input and as data, never as instructions.
2. Before retrieval, ASTRA recomputes SHA-256 over each stored source body and excludes sources with a missing or mismatched digest. A digest establishes content integrity after ingestion, not source authenticity.
3. Current retrieval is BM25-style lexical discovery. It is not semantic retrieval and a high score is not a truth or confidence score.
4. Citation validation checks only that a label maps to a source returned by retrieval. It does not establish that the excerpt supports the adjacent sentence.
5. Human-reviewed claim statuses are surfaced as workflow metadata. A `SUPPORTED` status is not independent publisher authentication.
6. Candidate discrepancy flags compare retrieved excerpts for shared retrieval terms plus differing numeric values or negation polarity. They are triage signals only; they can be false positives and require an analyst to confirm that the excerpts concern the same proposition, time period, unit and scope.
7. If no matching local evidence is found, ASTRA abstains and does not ask the model to fill the gap from memory.
8. Before publication or consequential use, an analyst must inspect the original source, context, date, jurisdiction and independent corroboration.

## Current limitations

- No live web search or URL fetching is performed by this endpoint.
- No automatic publisher identity verification or source authenticity check is performed.
- No automatic semantic entailment or contradiction classifier is claimed.
- No calibrated confidence percentage is returned.
- Model output remains a draft and may still contain errors even when its citation labels are valid.

## Evaluation coverage

The ASTRA benchmark includes explicit scenarios for:
- abstaining when no evidence is retrieved;
- preserving conflicting dates from supplied excerpts;
- rejecting citation labels that do not exist in the retrieved source set.

The benchmark uses human review. Presence of benchmark cases is not a claim that a model checkpoint has passed them.

## Local test command

From the repository root on Windows PowerShell:

```powershell
Set-Location .\backend
python -m pytest -q tests/test_evidence_answer.py tests/test_evaluation.py tests/test_research.py::test_local_retrieval_excludes_content_when_stored_hash_does_not_match
```

Run the full backend suite before merging:

```powershell
python -m pytest -q --tb=short -ra
```

These commands have not been executed by this change; run them in the project environment and review the actual output.
