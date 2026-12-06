import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from app import runtime, video, video_job_store
from app.config import Settings
from app.main import app


def test_native_model_catalog_reports_training_required_without_checkpoint(tmp_path, monkeypatch):
    settings = Settings(model_provider="astra_native", native_model_dir=str(tmp_path))
    monkeypatch.setattr(runtime, "get_settings", lambda: settings)

    with TestClient(app) as client:
        response = client.get("/api/models")

    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "astra_native"
    assert payload["ready"] is False
    assert payload["status"] == "checkpoint_missing"
    assert payload["models"][0]["ready"] is False
    assert "no trained checkpoint" in payload["models"][0]["detail"].lower()


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and FFprobe are required for the real documentary API integration test.",
)
def test_documentary_api_upload_render_status_and_download_round_trip(
    tmp_path, monkeypatch
):
    jobs_dir = tmp_path / "video-jobs"
    monkeypatch.setattr(video, "VIDEO_JOBS_DIR", jobs_dir)
    monkeypatch.setattr(video_job_store, "VIDEO_JOBS_DIR", jobs_dir)
    monkeypatch.setattr(video_job_store, "DB_PATH", jobs_dir / "jobs.sqlite3")

    narration = tmp_path / "narration.mp3"
    generated = subprocess.run(
        [
            shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=740:duration=1.5",
            "-codec:a", "libmp3lame", str(narration),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert generated.returncode == 0, generated.stderr

    with TestClient(app) as client:
        submitted = client.post(
            "/api/video/render",
            files={"audio": ("narration.mp3", narration.read_bytes(), "audio/mpeg")},
            data={
                "script": "ASTRA documentary release gate integration test.",
                "title": "ASTRA End-to-End Verification",
                "render_mode": "preview",
            },
        )
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]

        status = client.get(f"/api/video/jobs/{job_id}")
        assert status.status_code == 200, status.text
        job = status.json()
        assert job["status"] == "completed", job
        assert job["progress"] == 100
        assert job["metadata"]["resolution"] == "960x540"
        assert job["download_url"] == f"/api/video/jobs/{job_id}/download"

        download = client.get(job["download_url"])
        assert download.status_code == 200
        assert download.headers["content-type"] == "video/mp4"
        assert len(download.content) > 1000

        exported = tmp_path / "downloaded.mp4"
        exported.write_bytes(download.content)

    probe = subprocess.run(
        [
            shutil.which("ffprobe"), "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height",
            "-of", "json", str(exported),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert probe.returncode == 0, probe.stderr
    assert '"codec_type": "video"' in probe.stdout
    assert '"codec_name": "h264"' in probe.stdout
    assert '"width": 960' in probe.stdout
    assert '"height": 540' in probe.stdout
    assert '"codec_type": "audio"' in probe.stdout
