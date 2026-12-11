import asyncio

from app import evidence_answer


def _research_result(sources):
    return {
        "sources": sources,
        "source_count": len(sources),
        "retrieval_mode": "LOCAL_EVIDENCE_LEDGER_ONLY",
        "limitations": ["No live web retrieval was performed."],
    }


def _source(source_id="source-1"):
    return {
        "source_id": source_id,
        "title": "User supplied advisory",
        "publisher": "Not authenticated",
        "canonical_url": None,
        "content_sha256": "a" * 64,
        "inspection_status": "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED",
        "retrieval_score": 1.25,
        "snippets": [{
            "text": "The supplied advisory says the payment request was unexpected.",
            "start_offset": 0,
            "end_offset": 70,
            "matched_terms": ["payment", "request"],
        }],
    }


def test_answer_abstains_without_local_evidence_and_does_not_call_model(monkeypatch):
    monkeypatch.setattr(
        evidence_answer, "run_research",
        lambda *args, **kwargs: _research_result([]),
    )
    monkeypatch.setattr(
        evidence_answer, "list_claims",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("claims should not be loaded")),
    )
    monkeypatch.setattr(
        evidence_answer, "chat",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("model must not be called")),
    )

    result = asyncio.run(evidence_answer.create_evidence_grounded_answer(
        "What happened?", owner_id="owner-1"
    ))

    assert result["status"] == "INSUFFICIENT_LOCAL_EVIDENCE"
    assert result["model_invoked"] is False
    assert result["sources"] == []
    assert "No matching local evidence" in result["answer"]


def test_answer_uses_only_retrieved_citation_labels_and_surfaces_reviewed_dispute(monkeypatch):
    source = _source()
    monkeypatch.setattr(
        evidence_answer, "run_research",
        lambda *args, **kwargs: _research_result([source]),
    )
    monkeypatch.setattr(
        evidence_answer, "list_claims",
        lambda **kwargs: [{
            "id": "claim-1",
            "text": "The payment request was unexpected.",
            "status": "DISPUTED",
            "rationale": "A second supplied source conflicts.",
            "source_ids": ["source-1"],
        }],
    )

    captured = {}

    async def fake_chat(messages, model=None):
        captured["messages"] = messages
        return "The excerpt describes an unexpected payment request [S1]."

    monkeypatch.setattr(evidence_answer, "chat", fake_chat)

    result = asyncio.run(evidence_answer.create_evidence_grounded_answer(
        "What does the advisory say?", owner_id="owner-1"
    ))

    assert result["status"] == "EVIDENCE_BOUNDED_DRAFT_REQUIRES_HUMAN_REVIEW"
    assert result["citation_validation"]["valid_labels"] == ["S1"]
    assert result["citation_validation"]["used_labels"] == ["S1"]
    assert result["citation_validation"]["unknown_labels"] == []
    assert result["sources"][0]["source_id"] == "source-1"
    assert "unexpected payment request" in result["sources"][0]["retrieved_excerpts"][0]["text"]
    assert result["contradictions_and_disputes"][0]["review_status"] == "DISPUTED"
    assert "untrusted data" in captured["messages"][1]["content"].lower()
    assert "citation entailment is not automated" in result["limitations"][-2].lower()


def test_unknown_model_citation_is_removed_and_status_is_downgraded(monkeypatch):
    monkeypatch.setattr(
        evidence_answer, "run_research",
        lambda *args, **kwargs: _research_result([_source()]),
    )
    monkeypatch.setattr(evidence_answer, "list_claims", lambda **kwargs: [])

    async def fake_chat(messages, model=None):
        return "This is established by the source [S9]."

    monkeypatch.setattr(evidence_answer, "chat", fake_chat)

    result = asyncio.run(evidence_answer.create_evidence_grounded_answer(
        "What is established?", owner_id="owner-1"
    ))

    assert result["status"] == "INVALID_CITATION_REFERENCES_REVIEW_REQUIRED"
    assert result["citation_validation"]["unknown_labels"] == ["S9"]
    assert "[S9]" not in result["answer"]
    assert "[INVALID CITATION REMOVED]" in result["answer"]


def test_source_context_does_not_promote_user_supplied_metadata_to_authentication():
    context, references = evidence_answer._build_source_context([_source()])

    assert "[S1]" in context
    assert "untrusted data" in context.lower()
    assert references[0]["inspection_status"] == "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"



def test_cross_source_numeric_difference_is_only_a_candidate_discrepancy():
    references = [
        {
            "label": "S1",
            "retrieved_excerpts": [{
                "text": "The incident report date was 12 March 2026.",
                "matched_terms": ["incident", "report", "date"],
            }],
        },
        {
            "label": "S2",
            "retrieved_excerpts": [{
                "text": "The incident report date was 14 March 2026.",
                "matched_terms": ["incident", "report", "date"],
            }],
        },
    ]

    result = evidence_answer._detect_candidate_discrepancies(references)

    assert len(result) == 1
    assert result[0]["status"] == "POTENTIAL_DISCREPANCY_REQUIRES_HUMAN_REVIEW"
    assert result[0]["source_labels"] == ["S1", "S2"]
    assert result[0]["signals"][0]["type"] == "DIFFERENT_NUMERIC_VALUES"
    assert result[0]["signals"][0]["left_values"] == ["12"]
    assert result[0]["signals"][0]["right_values"] == ["14"]
    assert "not a contradiction finding" in result[0]["warning"]



def test_model_unavailable_returns_retrieved_evidence_without_fake_synthesis(monkeypatch):
    from app.ollama import OllamaError

    monkeypatch.setattr(
        evidence_answer, "run_research",
        lambda *args, **kwargs: _research_result([_source()]),
    )
    monkeypatch.setattr(evidence_answer, "list_claims", lambda **kwargs: [])

    async def unavailable_chat(messages, model=None):
        raise OllamaError("ASTRA Native checkpoint is unavailable.")

    monkeypatch.setattr(evidence_answer, "chat", unavailable_chat)

    result = asyncio.run(evidence_answer.create_evidence_grounded_answer(
        "What does the source say?", owner_id="owner-1"
    ))

    assert result["status"] == "EVIDENCE_AVAILABLE_MODEL_UNAVAILABLE"
    assert result["model_invoked"] is True
    assert result["sources"][0]["label"] == "S1"
    assert result["citation_validation"]["used_labels"] == []
    assert "No generated synthesis" in result["answer"]



def test_answer_abstains_when_all_matching_sources_fail_hash_integrity(monkeypatch):
    result_data = _research_result([])
    result_data["integrity_failures"] = [{
        "source_id": "source-1",
        "status": "CONTENT_HASH_MISMATCH",
    }]
    monkeypatch.setattr(
        evidence_answer, "run_research",
        lambda *args, **kwargs: result_data,
    )
    monkeypatch.setattr(
        evidence_answer, "chat",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("model must not be called")),
    )

    result = asyncio.run(evidence_answer.create_evidence_grounded_answer(
        "What happened?", owner_id="owner-1"
    ))

    assert result["status"] == "EVIDENCE_INTEGRITY_CHECK_FAILED"
    assert result["integrity_failures"][0]["status"] == "CONTENT_HASH_MISMATCH"
    assert result["model_invoked"] is False
