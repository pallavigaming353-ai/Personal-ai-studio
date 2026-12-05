from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_video_render_returns_mp4_and_metadata_headers(tmp_path, monkeypatch):
    output = tmp_path / "rendered.mp4"
    output.write_bytes(b"fake-mp4-content")

    def fake_render(audio_bytes, audio_name, script, title, aspect_ratio, visuals, scene_timeline_json, caption_style, background_music=None, sound_effect=None, music_volume=0.18, sfx_volume=0.65, sfx_start_seconds=0.0, duck_music=True, render_mode="final"):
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

    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["x-astra-duration-seconds"] == "3.25"
    assert response.headers["x-astra-subtitle-timing"] == "estimated_word_weighted_karaoke"
    assert response.headers["x-astra-caption-style"] == "cinematic"
    assert response.headers["x-astra-aspect-ratio"] == "16:9"
    assert response.headers["x-astra-visual-assets"] == "0"
    assert response.headers["x-astra-scene-count"] == "0"
    assert response.content == b"fake-mp4-content"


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

    def fake_render(audio_bytes, audio_name, script, title, aspect_ratio, visuals, scene_timeline_json, caption_style, background_music=None, sound_effect=None, music_volume=0.18, sfx_volume=0.65, sfx_start_seconds=0.0, duck_music=True, render_mode="final"):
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

    assert response.status_code == 200
    assert response.headers["x-astra-scene-count"] == "1"
    assert response.content == b"timeline-mp4"


def test_video_render_accepts_optional_music_and_sfx_tracks(tmp_path, monkeypatch):
    output = tmp_path / "multitrack.mp4"
    output.write_bytes(b"multitrack-mp4")
    captured = {}

    def fake_render(audio_bytes, audio_name, script, title, aspect_ratio, visuals, scene_timeline_json, caption_style, background_music=None, sound_effect=None, music_volume=0.18, sfx_volume=0.65, sfx_start_seconds=0.0, duck_music=True, render_mode="final"):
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

    assert response.status_code == 200
    assert captured["background_music"] == (b"music-bytes", "music.mp3")
    assert captured["sound_effect"] == (b"effect-bytes", "alert.wav")
    assert captured["music_volume"] == 0.22
    assert captured["sfx_volume"] == 0.75
    assert captured["sfx_start_seconds"] == 1.2
    assert captured["duck_music"] is True
    assert captured["render_mode"] == "final"
    assert response.headers["x-astra-background-music"] == "true"
    assert response.headers["x-astra-music-ducking"] == "true"
    assert response.headers["x-astra-sound-effect"] == "true"


def test_video_render_accepts_preview_mode(tmp_path, monkeypatch):
    output = tmp_path / "preview.mp4"
    output.write_bytes(b"preview-mp4")

    def fake_render(audio_bytes, audio_name, script, title, aspect_ratio, visuals, scene_timeline_json, caption_style, background_music=None, sound_effect=None, music_volume=0.18, sfx_volume=0.65, sfx_start_seconds=0.0, duck_music=True, render_mode="final"):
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
    assert response.status_code == 200
    assert response.headers["x-astra-render-mode"] == "preview"
    assert response.headers["x-astra-resolution"] == "960x540"
