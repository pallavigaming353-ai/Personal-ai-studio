import shutil
import subprocess

import pytest

from app import video


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and FFprobe are required for the local renderer integration test.",
)
def test_real_ffmpeg_render_creates_1080p_mp4(tmp_path, monkeypatch):
    audio_path = tmp_path / "test-narration.mp3"
    generated = subprocess.run(
        [
            shutil.which("ffmpeg"),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=2",
            "-codec:a",
            "libmp3lame",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert generated.returncode == 0, generated.stderr

    monkeypatch.setattr(video, "VIDEO_JOBS_DIR", tmp_path / "jobs")
    output_path, metadata = video.render_documentary_video(
        audio_path.read_bytes(),
        audio_path.name,
        "This is an ASTRA renderer integration test.",
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert metadata["resolution"] == "1920x1080"
    assert metadata["frame_rate"] == 30
    assert metadata["subtitle_timing"] == "estimated_word_weighted_karaoke"

    probe = subprocess.run(
        [
            shutil.which("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name",
            "-of",
            "default=noprint_wrappers=1",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert probe.returncode == 0, probe.stderr
    assert "width=1920" in probe.stdout
    assert "height=1080" in probe.stdout
    assert "codec_name=h264" in probe.stdout


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and FFprobe are required for the local renderer integration test.",
)
def test_scene_visual_render_creates_video_from_uploaded_images(tmp_path, monkeypatch):
    audio_path = tmp_path / "scene-narration.mp3"
    generated_audio = subprocess.run(
        [
            shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-codec:a", "libmp3lame", str(audio_path),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert generated_audio.returncode == 0, generated_audio.stderr

    visual_paths = [tmp_path / "scene-one.png", tmp_path / "scene-two.png"]
    for path, color in zip(visual_paths, ["0x18304A", "0x6B2737"]):
        generated_image = subprocess.run(
            [
                shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", f"color=c={color}:s=640x360",
                "-frames:v", "1", str(path),
            ],
            capture_output=True, text=True, check=False, timeout=30,
        )
        assert generated_image.returncode == 0, generated_image.stderr

    monkeypatch.setattr(video, "VIDEO_JOBS_DIR", tmp_path / "visual-jobs")
    output_path, metadata = video.render_documentary_video(
        audio_path.read_bytes(),
        audio_path.name,
        "Scene one. Scene two.",
        "Scene Render Integration",
        "16:9",
        [(path.read_bytes(), path.name) for path in visual_paths],
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert metadata["visual_assets"] == 2
    assert metadata["render_style"] == "timed_scene_timeline_with_animated_motion_graphics_and_animated_captions"


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and FFprobe are required for the local renderer integration test.",
)
def test_manual_scene_timeline_renders_different_scene_durations_and_headings(tmp_path, monkeypatch):
    import json

    audio_path = tmp_path / "timeline-narration.mp3"
    generated_audio = subprocess.run(
        [
            shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=520:duration=2",
            "-codec:a", "libmp3lame", str(audio_path),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert generated_audio.returncode == 0, generated_audio.stderr

    visual_paths = [tmp_path / "first.png", tmp_path / "second.png"]
    for path, color in zip(visual_paths, ["0x18304A", "0x6B2737"]):
        result = subprocess.run(
            [
                shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", f"color=c={color}:s=640x360",
                "-frames:v", "1", str(path),
            ],
            capture_output=True, text=True, check=False, timeout=30,
        )
        assert result.returncode == 0, result.stderr

    raw_timeline = json.dumps([
        {"asset_index": 0, "duration_seconds": 0.7, "title": "Opening scene", "motion": "static", "graphic": "notification"},
        {"asset_index": 1, "duration_seconds": None, "title": "Investigation", "motion": "pan_left", "transition": "dissolve"},
    ])
    monkeypatch.setattr(video, "VIDEO_JOBS_DIR", tmp_path / "timeline-jobs")
    output_path, metadata = video.render_documentary_video(
        audio_path.read_bytes(),
        audio_path.name,
        "The opening. The investigation continues.",
        "Timeline Integration",
        "16:9",
        [(path.read_bytes(), path.name) for path in visual_paths],
        raw_timeline,
    )

    assert output_path.exists()
    assert metadata["scene_count"] == 2
    assert metadata["motion_graphics"] == ["notification"]
    assert metadata["transitions"] == ["dissolve"]
    assert metadata["scene_timeline"][0]["start_seconds"] == 0.0
    assert metadata["scene_timeline"][0]["end_seconds"] == 0.7
    assert metadata["scene_timeline"][1]["end_seconds"] == metadata["duration_seconds"]
    assert metadata["render_style"] == "timed_scene_timeline_with_animated_motion_graphics_and_animated_captions"

@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and FFprobe are required for the local renderer integration test.",
)
def test_background_music_ducking_and_sfx_are_mixed_into_mp4(tmp_path, monkeypatch):
    def make_tone(filename, frequency, duration):
        path = tmp_path / filename
        result = subprocess.run(
            [
                shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", f"sine=frequency={frequency}:duration={duration}",
                "-codec:a", "libmp3lame", str(path),
            ],
            capture_output=True, text=True, check=False, timeout=30,
        )
        assert result.returncode == 0, result.stderr
        return path

    narration = make_tone("narration.mp3", 520, 2)
    music = make_tone("music.mp3", 220, 1)
    effect = make_tone("effect.mp3", 1100, 0.5)
    monkeypatch.setattr(video, "VIDEO_JOBS_DIR", tmp_path / "audio-jobs")

    output_path, metadata = video.render_documentary_video(
        narration.read_bytes(),
        narration.name,
        "Narration with background music and a sound effect.",
        background_music=(music.read_bytes(), music.name),
        sound_effect=(effect.read_bytes(), effect.name),
        music_volume=0.16,
        sfx_volume=0.5,
        sfx_start_seconds=0.4,
        duck_music=True,
    )

    assert output_path.exists()
    assert metadata["background_music"] is True
    assert metadata["music_ducking"] is True
    assert metadata["sound_effect"] is True

    probe = subprocess.run(
        [
            shutil.which("ffprobe"), "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name", "-of", "default=noprint_wrappers=1",
            str(output_path),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert probe.returncode == 0, probe.stderr
    assert "codec_name=aac" in probe.stdout



@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and FFprobe are required for the local renderer integration test.",
)
def test_preview_mode_renders_half_resolution_mp4(tmp_path, monkeypatch):
    audio_path = tmp_path / "preview-narration.mp3"
    generated = subprocess.run(
        [
            shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=660:duration=1.5",
            "-codec:a", "libmp3lame", str(audio_path),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert generated.returncode == 0, generated.stderr
    monkeypatch.setattr(video, "VIDEO_JOBS_DIR", tmp_path / "preview-jobs")
    output_path, metadata = video.render_documentary_video(
        audio_path.read_bytes(), audio_path.name,
        "A low resolution preview integration test.",
        render_mode="preview",
    )
    assert output_path.exists()
    assert metadata["render_mode"] == "preview"
    assert metadata["resolution"] == "960x540"


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="FFmpeg and FFprobe are required for the local renderer integration test.",
)
def test_video_clip_scene_renders_into_documentary(tmp_path, monkeypatch):
    narration = tmp_path / "clip-narration.mp3"
    audio_result = subprocess.run(
        [
            shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=620:duration=2",
            "-codec:a", "libmp3lame", str(narration),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert audio_result.returncode == 0, audio_result.stderr

    clip = tmp_path / "source-clip.mp4"
    clip_result = subprocess.run(
        [
            shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=1",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert clip_result.returncode == 0, clip_result.stderr

    monkeypatch.setattr(video, "VIDEO_JOBS_DIR", tmp_path / "video-clip-jobs")
    output_path, metadata = video.render_documentary_video(
        narration.read_bytes(),
        narration.name,
        "A moving source clip is used in this documentary scene.",
        visuals=[(clip.read_bytes(), clip.name)],
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert metadata["visual_assets"] == 1
    assert metadata["video_clip_assets"] == 1

    probe = subprocess.run(
        [
            shutil.which("ffprobe"), "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,codec_name",
            "-of", "default=noprint_wrappers=1", str(output_path),
        ],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert probe.returncode == 0, probe.stderr
    assert "width=1920" in probe.stdout
    assert "height=1080" in probe.stdout
    assert "codec_name=h264" in probe.stdout
