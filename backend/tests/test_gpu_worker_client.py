from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import Settings
from app import gpu_worker_client


def test_gpu_worker_url_requires_https():
    with pytest.raises(ValidationError):
        Settings(ASTRA_GPU_WORKER_URL="http://gpu-worker.example")


def test_gpu_worker_url_normalizes_https_url():
    settings = Settings(ASTRA_GPU_WORKER_URL="https://gpu-worker.example/")
    assert settings.gpu_worker_url == "https://gpu-worker.example"


def test_missing_remote_worker_uses_procedural_fallback(monkeypatch):
    monkeypatch.setattr(
        gpu_worker_client,
        "get_settings",
        lambda: SimpleNamespace(gpu_worker_url="", gpu_worker_token=""),
    )
    status = gpu_worker_client.get_worker_status()
    assert status["configured"] is False
    assert status["connected"] is False
    assert status["mode"] == "procedural_fallback"
    assert status["free_only"] is True
