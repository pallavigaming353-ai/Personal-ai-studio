from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_video_render_returns_mp4_and_metadata_headers(tmp_path, monkeypatch):
    output = tmp_path / "rendered.mp4"
    output.write_bytes(b"fake-mp4-content")

    def fake_render(audio_bytes, audio_name, script, title, aspect_ratio, visuals, scene_timeline_json, caption_style, background_music=None, sound_effect=None, music_volume=0.18, sfx_volume=0.65, sfx_start_seconds=0.0, duck_music=True, render_mode="final", **kwargs):
        assert audio_bytes == b"fake-audio"
        assert audio_name == "voice.mp3"
        assert script == "A verified test script."
        assert title == "Decode Cyber Crime Documentary"
        assert aspect_ratio == "16:9"
        assert visuals == []
        assert scene_timeline_json is None
        assert caption_style == "cinematic"
        return output, {
            "duration_seconds": 3.25,
            "resolution": "1920x1080",
            "aspect_ratio": "16:9",
            "title": "Decode Cyber Crime Documentary",
            "visual_assets": 0,
            "scene_count": 0,
            "scene_timeline": [],
            "frame_rate": 30,
            "subtitle_timing": "estimated_word_weighted_karaoke",
            "caption_style": "cinematic",
            "render_style": "navy_background_animated_audio_waveform",
        }

    monkeypatch.setattr("app.main.render_documentary_video", fake_render)
    response = client.post(
        "/api/video/render",
        files={"audio": ("voice.mp3", b"fake-audio", "audio/mpeg")},
        data={"script": "A verified test script."},
    )

    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/api/video/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["status"] == "completed"
    assert status.json()["progress"] == 100
    assert status.json()["metadata"]["duration_seconds"] == 3.25
    assert status.json()["metadata"]["subtitle_timing"] == "estimated_word_weighted_karaoke"
    assert status.json()["metadata"]["caption_style"] == "cinematic"
    assert status.json()["metadata"]["aspect_ratio"] == "16:9"
    assert status.json()["metadata"]["visual_assets"] == 0
    assert status.json()["metadata"]["scene_count"] == 0
    download = client.get(f"/api/video/jobs/{job_id}/download")
    assert download.status_code == 200
    assert download.headers["content-type"] == "video/mp4"
    assert download.content == b"fake-mp4-content"


def test_video_render_rejects_missing_script():
    response = client.post(
        "/api/video/render",
        files={"audio": ("voice.mp3", b"fake-audio", "audio/mpeg")},
        data={"script": ""},
    )
    assert response.status_code == 422


def test_video_render_accepts_scene_timeline_form_field(tmp_path, monkeypatch):
    output = tmp_path / "timeline-render.mp4"
    output.write_bytes(b"timeline-mp4")

    def fake_render(audio_bytes, audio_name, script, title, aspect_ratio, visuals, scene_timeline_json, caption_style, background_music=None, sound_effect=None, music_volume=0.18, sfx_volume=0.65, sfx_start_seconds=0.0, duck_music=True, render_mode="final", **kwargs):
        assert scene_timeline_json == '[{"asset_index":0,"duration_seconds":null,"title":"Opening","motion":"slow_zoom"}]'
        assert len(visuals) == 1
        assert caption_style == "cinematic"
        return output, {
            "duration_seconds": 3.0,
            "resolution": "1920x1080",
            "aspect_ratio": "16:9",
            "title": title,
            "visual_assets": 1,
            "scene_count": 1,
            "scene_timeline": [{"asset_index": 0, "start_seconds": 0.0, "end_seconds": 3.0}],
            "frame_rate": 30,
            "subtitle_timing": "estimated_word_weighted_karaoke",
            "caption_style": "cinematic",
            "render_style": "timed_scene_timeline_motion_graphics_with_audio_waveform",
        }

    monkeypatch.setattr("app.main.render_documentary_video", fake_render)
    response = client.post(
        "/api/video/render",
        files=[
            ("audio", ("voice.mp3", b"fake-audio", "audio/mpeg")),
            ("visual_files", ("scene.png", b"fake-image", "image/png")),
        ],
        data={
            "script": "A verified test script.",
            "scene_timeline": '[{"asset_index":0,"duration_seconds":null,"title":"Opening","motion":"slow_zoom"}]',
        },
    )

    assert response.status_code == 202
    job = client.get(f"/api/video/jobs/{response.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert job["metadata"]["scene_count"] == 1
    assert client.get(f"/api/video/jobs/{response.json()['job_id']}/download").content == b"timeline-mp4"


def test_video_render_accepts_optional_music_and_sfx_tracks(tmp_path, monkeypatch):
    output = tmp_path / "multitrack.mp4"
    output.write_bytes(b"multitrack-mp4")
    captured = {}

    def fake_render(audio_bytes, audio_name, script, title, aspect_ratio, visuals, scene_timeline_json, caption_style, background_music=None, sound_effect=None, music_volume=0.18, sfx_volume=0.65, sfx_start_seconds=0.0, duck_music=True, render_mode="final", **kwargs):
        captured.update({
            "background_music": background_music,
            "sound_effect": sound_effect,
            "music_volume": music_volume,
            "sfx_volume": sfx_volume,
            "sfx_start_seconds": sfx_start_seconds,
            "duck_music": duck_music,
            "render_mode": render_mode,
        })
        return output, {
            "duration_seconds": 2.0,
            "aspect_ratio": "16:9",
            "subtitle_timing": "estimated_word_weighted_karaoke",
            "caption_style": "cinematic",
            "render_style": "multitrack_audio",
            "visual_assets": 0,
            "scene_count": 0,
            "background_music": True,
            "music_ducking": True,
            "sound_effect": True,
            "render_mode": render_mode,
            "resolution": "960x540" if render_mode == "preview" else "1920x1080",
        }

    monkeypatch.setattr("app.main.render_documentary_video", fake_render)
    response = client.post(
        "/api/video/render",
        files=[
            ("audio", ("voice.mp3", b"voice", "audio/mpeg")),
            ("background_music", ("music.mp3", b"music-bytes", "audio/mpeg")),
            ("sound_effect", ("alert.wav", b"effect-bytes", "audio/wav")),
        ],
        data={
            "script": "A verified test script.",
            "music_volume": "0.22",
            "sfx_volume": "0.75",
            "sfx_start_seconds": "1.2",
            "duck_music": "true",
        },
    )

    assert response.status_code == 202
    job = client.get(f"/api/video/jobs/{response.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert captured["background_music"] == (b"music-bytes", "music.mp3")
    assert captured["sound_effect"] == (b"effect-bytes", "alert.wav")
    assert captured["music_volume"] == 0.22
    assert captured["sfx_volume"] == 0.75
    assert captured["sfx_start_seconds"] == 1.2
    assert captured["duck_music"] is True
    assert captured["render_mode"] == "final"
    assert job["metadata"]["background_music"] is True
    assert job["metadata"]["music_ducking"] is True
    assert job["metadata"]["sound_effect"] is True


def test_video_render_accepts_preview_mode(tmp_path, monkeypatch):
    output = tmp_path / "preview.mp4"
    output.write_bytes(b"preview-mp4")

    def fake_render(audio_bytes, audio_name, script, title, aspect_ratio, visuals, scene_timeline_json, caption_style, background_music=None, sound_effect=None, music_volume=0.18, sfx_volume=0.65, sfx_start_seconds=0.0, duck_music=True, render_mode="final", **kwargs):
        assert render_mode == "preview"
        return output, {
            "duration_seconds": 2.0,
            "aspect_ratio": "16:9",
            "resolution": "960x540",
            "render_mode": "preview",
            "subtitle_timing": "estimated_word_weighted_karaoke",
            "caption_style": "cinematic",
            "render_style": "preview",
            "visual_assets": 0,
            "scene_count": 0,
        }

    monkeypatch.setattr("app.main.render_documentary_video", fake_render)
    response = client.post(
        "/api/video/render",
        files={"audio": ("voice.mp3", b"voice", "audio/mpeg")},
        data={"script": "Preview this documentary.", "render_mode": "preview"},
    )
    assert response.status_code == 202
    job = client.get(f"/api/video/jobs/{response.json()['job_id']}").json()
    assert job["status"] == "completed"
    assert job["metadata"]["render_mode"] == "preview"
    assert job["metadata"]["resolution"] == "960x540"
