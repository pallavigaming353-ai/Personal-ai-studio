import time

from app import video_job_store as store


def _use_temp_store(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "VIDEO_JOBS_DIR", tmp_path)
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "jobs.sqlite3")


def test_video_job_store_persists_state_and_metadata(monkeypatch, tmp_path):
    _use_temp_store(monkeypatch, tmp_path)
    store.initialize_video_job_store()
    store.create_video_job("job-1")
    store.update_video_job(
        "job-1",
        status="completed",
        stage="Ready",
        progress=100,
        output_path=str(tmp_path / "render.mp4"),
        filename="render.mp4",
        metadata={"resolution": "1920x1080", "duration_seconds": 10.0},
    )

    job = store.get_video_job("job-1")
    assert job["status"] == "completed"
    assert job["progress"] == 100
    assert job["metadata"] == {"resolution": "1920x1080", "duration_seconds": 10.0}
    assert store.list_video_jobs()[0]["job_id"] == "job-1"


def test_startup_marks_active_jobs_interrupted_but_keeps_completed(monkeypatch, tmp_path):
    _use_temp_store(monkeypatch, tmp_path)
    store.initialize_video_job_store()
    store.create_video_job("queued-job")
    store.create_video_job("running-job")
    store.create_video_job("done-job")
    store.update_video_job("running-job", status="running", progress=47)
    store.update_video_job("done-job", status="completed", progress=100)

    store.initialize_video_job_store()

    assert store.get_video_job("queued-job")["status"] == "interrupted"
    assert store.get_video_job("running-job")["status"] == "interrupted"
    assert store.get_video_job("done-job")["status"] == "completed"


def test_prune_keeps_recent_jobs_and_removes_old_terminal_records(monkeypatch, tmp_path):
    _use_temp_store(monkeypatch, tmp_path)
    store.initialize_video_job_store()
    store.create_video_job("old")
    store.update_video_job("old", status="failed")
    time.sleep(0.002)
    store.create_video_job("new")
    store.prune_video_jobs(keep=1)

    assert store.get_video_job("new") is not None
    assert store.get_video_job("old") is None
