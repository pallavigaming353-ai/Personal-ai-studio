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
    assert metadata["subtitle_timing"] == "estimated_from_script_word_count"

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
    assert metadata["render_style"] == "scene_image_motion_graphics_with_audio_waveform"
