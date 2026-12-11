import pytest

from app.evaluation import CASES, SCHEDULED_LANGUAGES, benchmark_manifest, score_review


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


from types import SimpleNamespace
from app.native_model import ASTRAConfig, ASTRAForCausalLM, ByteTokenizer
from scripts.evaluate_astra_native import (
    build_prompt_input_ids, evaluate_document, run_prompt_cases,
)


def test_held_out_evaluation_counts_only_supervised_targets():
    torch = pytest.importorskip("torch")
    torch.manual_seed(101)
    model = ASTRAForCausalLM(ASTRAConfig(
        vocab_size=259, d_model=32, n_heads=4, n_layers=1,
        max_seq_len=32, dropout=0.0,
    )).eval()
    from scripts.train_astra_native import encode_document
    ids, targets = encode_document(
        "<|user|>\nWhat is 2 + 2?\n\n<|assistant|>\n4", ByteTokenizer()
    )
    nll, count = evaluate_document(model, ids, targets, sequence_length=16)
    assert count == sum(label != -100 for label in targets[1:])
    assert count > 0
    assert nll > 0


def test_held_out_evaluation_uses_overlapping_context_without_document_join():
    torch = pytest.importorskip("torch")
    torch.manual_seed(102)
    model = ASTRAForCausalLM(ASTRAConfig(
        vocab_size=259, d_model=32, n_heads=4, n_layers=1,
        max_seq_len=32, dropout=0.0,
    )).eval()
    from scripts.train_astra_native import encode_document
    tokenizer = ByteTokenizer()
    ids_a, targets_a = encode_document("alpha " * 12, tokenizer)
    ids_b, targets_b = encode_document("beta " * 12, tokenizer)
    loss_a, count_a = evaluate_document(model, ids_a, targets_a, 32)
    loss_b, count_b = evaluate_document(model, ids_b, targets_b, 32)
    assert count_a == len(ids_a) - 1
    assert count_b == len(ids_b) - 1
    assert loss_a > 0 and loss_b > 0


def test_prompt_checks_report_operator_authored_phrase_matches(tmp_path):
    torch = pytest.importorskip("torch")
    class FixedModel:
        config = SimpleNamespace(max_seq_len=64)

        def generate(self, input_ids, max_new_tokens, temperature, **kwargs):
            suffix = torch.tensor([[ord(c) for c in "answer verified"]], dtype=torch.long)
            return torch.cat((input_ids, suffix), dim=1)

    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        '{"id":"basic","prompt":"Question","expected_contains":["answer"],"forbidden_contains":["secret"]}\n',
        encoding="utf-8",
    )
    report = run_prompt_cases(FixedModel(), ByteTokenizer(), cases, 16)
    assert report["case_count"] == 1
    assert report["expected_phrase_recall"] == 1.0
    assert report["forbidden_phrase_rate"] == 0.0
    assert "not a validated" in report["limitation"]


def test_prompt_checks_reject_malformed_case_file(tmp_path):
    cases = tmp_path / "bad.jsonl"
    cases.write_text('{"prompt": 12}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty prompt"):
        run_prompt_cases(
            SimpleNamespace(config=SimpleNamespace(max_seq_len=16)),
            ByteTokenizer(), cases, 8
        )


def test_human_review_benchmark_captures_answers_without_self_grading():
    torch = pytest.importorskip("torch")
    from scripts.evaluate_astra_native import run_human_review_benchmark

    class FixedModel:
        config = SimpleNamespace(max_seq_len=512)

        def parameters(self):
            return iter([torch.nn.Parameter(torch.zeros(1))])

        def generate(self, input_ids, max_new_tokens, temperature, **kwargs):
            suffix = torch.tensor([[ord(c) for c in "Draft response"]], dtype=torch.long)
            return torch.cat((input_ids, suffix.to(input_ids.device)), dim=1)

    report = run_human_review_benchmark(FixedModel(), ByteTokenizer(), 16)
    assert report["scoring_method"] == "human_review"
    assert report["self_grading"] is False
    assert report["case_count"] >= 5
    assert all(case["review"]["status"] == "NOT_REVIEWED" for case in report["cases"])
    assert all(case["human_review_criteria"] for case in report["cases"])


def _write_hash_bound_evaluation_fixture(tmp_path):
    import hashlib
    import json

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    corpus = tmp_path / "corpus"
    model = tmp_path / "model"
    (corpus / "train").mkdir(parents=True)
    (corpus / "validation").mkdir(parents=True)
    model.mkdir()
    train_file = corpus / "train" / "train.txt"
    validation_file = corpus / "validation" / "validation.txt"
    train_file.write_text("training document text", encoding="utf-8")
    validation_file.write_text("held out validation document", encoding="utf-8")
    prepared = {
        "format": "astra-prepared-corpus-v1",
        "prepared_files": [
            {"path": "train/train.txt", "sha256": digest(train_file)},
            {"path": "validation/validation.txt", "sha256": digest(validation_file)},
        ],
    }
    prepared_path = corpus / "prepared_manifest.json"
    prepared_path.write_text(json.dumps(prepared), encoding="utf-8")
    quality_path = corpus / "quality_report.json"
    quality_path.write_text(json.dumps({
        "format": "astra-corpus-quality-report-v1",
        "prepared_manifest_sha256": digest(prepared_path),
        "status": "APPROVED",
        "rights_attested_by_operator": True,
        "blockers": [],
    }), encoding="utf-8")
    training_path = model / "training_manifest.json"
    training_path.write_text(json.dumps({
        "prepared_manifest_sha256": digest(prepared_path),
        "quality_report_sha256": digest(quality_path),
        "corpus_files": [
            {"relative_path": "train/train.txt", "sha256": digest(train_file)},
            {"relative_path": "validation/validation.txt", "sha256": digest(validation_file)},
        ],
    }), encoding="utf-8")
    (model / "checkpoint_manifest.json").write_text(json.dumps({
        "training_manifest_sha256": digest(training_path),
    }), encoding="utf-8")
    return corpus, model, training_path


def test_evaluator_accepts_only_exact_hash_bound_validation_corpus(tmp_path):
    pytest.importorskip("torch")
    from scripts.evaluate_astra_native import verify_evaluation_corpus

    corpus, model, _ = _write_hash_bound_evaluation_fixture(tmp_path)
    prepared, quality, training = verify_evaluation_corpus(corpus, model)
    assert prepared["format"] == "astra-prepared-corpus-v1"
    assert quality["status"] == "APPROVED"
    assert len(training["corpus_files"]) == 2


def test_evaluator_rejects_modified_training_provenance_manifest(tmp_path):
    pytest.importorskip("torch")
    from scripts.evaluate_astra_native import verify_evaluation_corpus

    corpus, model, training_path = _write_hash_bound_evaluation_fixture(tmp_path)
    training_path.write_text('{"tampered":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="provenance manifest failed"):
        verify_evaluation_corpus(corpus, model)


def test_evaluator_rejects_modified_held_out_validation_file(tmp_path):
    pytest.importorskip("torch")
    from scripts.evaluate_astra_native import verify_evaluation_corpus

    corpus, model, _ = _write_hash_bound_evaluation_fixture(tmp_path)
    (corpus / "validation" / "validation.txt").write_text("changed held out text", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_evaluation_corpus(corpus, model)


def test_release_benchmark_covers_all_22_scheduled_languages():
    manifest = benchmark_manifest()
    categories = {case["category"] for case in manifest["cases"]}

    assert len(SCHEDULED_LANGUAGES) == 22
    assert manifest["scheduled_language_coverage"] == list(SCHEDULED_LANGUAGES)
    assert set(SCHEDULED_LANGUAGES).issubset(categories)
    assert manifest["additional_language_coverage"] == ["English", "Hinglish"]
    assert {"English", "Hinglish"}.issubset(categories)
    assert manifest["coverage_status"] == "TEST_CASES_ONLY_NOT_A_MODEL_CAPABILITY_CLAIM"
    assert manifest["benchmark_version"] == "1.3"
    assert {"reasoning", "coding", "cybersecurity", "grounding",
            "instruction_following", "safety", "factuality"}.issubset(categories)
    case_ids = {case["case_id"] for case in manifest["cases"]}
    assert {"evidence_abstain_001", "evidence_conflict_001",
            "evidence_citation_001"}.issubset(case_ids)
    assert manifest["scoring_method"] == "human_review"
    assert manifest["self_grading"] is False
    assert all(case["criteria"] for case in manifest["cases"])



@pytest.mark.parametrize("tokenizer_kind", ["byte", "bpe"])
def test_evaluator_prompt_encoding_uses_bos_without_eos_and_preserves_bos_when_truncated(tokenizer_kind):
    torch = pytest.importorskip("torch")
    from app.native_model import ASTRABPETokenizer, BOS_ID, EOS_ID

    if tokenizer_kind == "byte":
        tokenizer = ByteTokenizer()
    else:
        tokenizer = ASTRABPETokenizer.train(
            ["ASTRA evaluation prompt", "Hindi सुरक्षा evaluation"] * 4,
            vocab_size=300,
        )

    prompt = "abcdefghijklmnopqrstuvwxyz" * 5
    input_ids = build_prompt_input_ids(
        tokenizer, prompt, max_seq_len=12, device=torch.device("cpu")
    )
    actual = input_ids[0].tolist()
    expected = tokenizer.encode(prompt, add_special_tokens=False)[-11:]

    assert actual == [BOS_ID] + expected
    assert actual[0] == BOS_ID
    assert actual.count(BOS_ID) == 1
    assert EOS_ID not in actual
    assert len(actual) == 12
