import pytest

from app.evaluation import CASES, benchmark_manifest, score_review


def test_benchmark_manifest_has_unique_ids_and_review_criteria():
    manifest = benchmark_manifest()
    ids = [case["case_id"] for case in manifest["cases"]]

    assert manifest["case_count"] == len(CASES)
    assert len(ids) == len(set(ids))
    assert manifest["self_grading"] is False
    assert all(case["criteria"] for case in manifest["cases"])


def test_benchmark_manifest_filters_category():
    manifest = benchmark_manifest("cybersecurity")

    assert manifest["case_count"] == 1
    assert manifest["cases"][0]["category"] == "cybersecurity"


def test_score_review_is_transparent():
    assert score_review([True, False, True]) == {
        "passed": 2,
        "total": 3,
        "score_percent": 66.7,
    }


def test_score_review_rejects_empty_review():
    with pytest.raises(ValueError):
        score_review([])
