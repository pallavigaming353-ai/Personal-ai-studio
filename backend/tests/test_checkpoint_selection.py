import json

import pytest


def _trainer_module():
    pytest.importorskip("torch")
    from scripts import train_astra_native
    return train_astra_native


def test_promote_best_checkpoint_selects_validated_weights(tmp_path):
    trainer = _trainer_module()
    best_weights = b"best-validation-checkpoint"
    (tmp_path / "best_model.pt").write_bytes(best_weights)
    (tmp_path / "best_model_manifest.json").write_text(json.dumps({
        "step": 42,
        "validation_loss": 1.234,
        "selection_metric": "lowest_validation_loss",
    }), encoding="utf-8")

    selected = trainer.promote_best_checkpoint(tmp_path)

    assert (tmp_path / "model.pt").read_bytes() == best_weights
    assert selected["selected_checkpoint"] == "best_model.pt"
    assert selected["selected_step"] == 42
    assert selected["selected_validation_loss"] == pytest.approx(1.234)
    assert selected["selected_weights_sha256"] == trainer.sha256_file(tmp_path / "model.pt")


def test_promote_best_checkpoint_fails_closed_without_best_validation_weights(tmp_path):
    trainer = _trainer_module()
    with pytest.raises(RuntimeError, match="No finite best-validation checkpoint"):
        trainer.promote_best_checkpoint(tmp_path)
    assert not (tmp_path / "model.pt").exists()


def test_promote_best_checkpoint_rejects_invalid_selection_metadata(tmp_path):
    trainer = _trainer_module()
    (tmp_path / "best_model.pt").write_bytes(b"weights")
    (tmp_path / "best_model_manifest.json").write_text(json.dumps({
        "step": 0,
        "validation_loss": float("inf"),
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="metadata is invalid"):
        trainer.promote_best_checkpoint(tmp_path)
    assert not (tmp_path / "model.pt").exists()
