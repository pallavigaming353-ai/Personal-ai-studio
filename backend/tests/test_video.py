import json

import pytest
from fastapi import HTTPException

from app.scene_timeline import build_scene_timeline
from app.video import align_scene_timeline_to_silence
from app.captions import build_animated_ass


def test_scene_timeline_resolves_last_scene_to_remaining_audio():
    timeline = build_scene_timeline(
        json.dumps([
            {"asset_index": 0, "duration_seconds": 4, "title": "The alert", "motion": "slow_zoom"},
            {"asset_index": 1, "duration_seconds": None, "title": "The investigation", "motion": "pan_left"},
        ]),
        visual_count=2,
        audio_duration=11.5,
    )

    assert timeline == [
        {
            "asset_index": 0,
            "start_seconds": 0.0,
            "end_seconds": 4.0,
            "title": "The alert",
            "motion": "slow_zoom",
            "graphic": "none",
        },
        {
            "asset_index": 1,
            "start_seconds": 4.0,
            "end_seconds": 11.5,
            "title": "The investigation",
            "motion": "pan_left",
            "graphic": "none",
        },
    ]


def test_scene_timeline_legacy_mode_distributes_images_evenly():
    timeline = build_scene_timeline(None, visual_count=2, audio_duration=10)

    assert timeline[0]["start_seconds"] == 0
    assert timeline[0]["end_seconds"] == 5
    assert timeline[1]["start_seconds"] == 5
    assert timeline[1]["end_seconds"] == 10


@pytest.mark.parametrize(
    "raw,visual_count,duration",
    [
        ("not-json", 1, 10),
        ("{}", 1, 10),
        ("[]", 1, 10),
        (json.dumps([{"asset_index": 3, "duration_seconds": None}]), 1, 10),
        (json.dumps([{"asset_index": 0, "duration_seconds": 0}]), 1, 10),
        (json.dumps([{"asset_index": 0, "duration_seconds": None, "motion": "spin"}]), 1, 10),
        (json.dumps([{"asset_index": 0, "duration_seconds": 3}]), 1, 10),
        (json.dumps([{"asset_index": 0, "duration_seconds": 12}]), 1, 10),
        (json.dumps([{"asset_index": 0, "duration_seconds": None, "transition": "spin"}]), 1, 10),
    ],
)
def test_invalid_scene_timelines_are_rejected(raw, visual_count, duration):
    with pytest.raises(HTTPException):
        build_scene_timeline(raw, visual_count, duration)


def test_scene_timeline_requires_images():
    with pytest.raises(HTTPException) as error:
        build_scene_timeline(json.dumps([{"asset_index": 0, "duration_seconds": None}]), 0, 10)
    assert error.value.status_code == 422


def test_scene_timeline_caps_scene_count():
    raw = json.dumps([{"asset_index": 0, "duration_seconds": None}] * 21)
    with pytest.raises(HTTPException) as error:
        build_scene_timeline(raw, 1, 10)
    assert error.value.status_code == 422



def test_scene_cuts_snap_to_nearby_silence_midpoints():
    timeline = [
        {"asset_index": 0, "start_seconds": 0.0, "end_seconds": 5.0, "title": "A", "motion": "static"},
        {"asset_index": 1, "start_seconds": 5.0, "end_seconds": 10.0, "title": "B", "motion": "static"},
    ]
    aligned, count = align_scene_timeline_to_silence(timeline, [4.4, 7.0], 10.0)

    assert count == 1
    assert aligned[0]["end_seconds"] == 4.4
    assert aligned[1]["start_seconds"] == 4.4
    assert aligned[1]["end_seconds"] == 10.0


def test_scene_timing_keeps_estimated_boundary_when_no_silence_is_nearby():
    timeline = [
        {"asset_index": 0, "start_seconds": 0.0, "end_seconds": 5.0, "title": "A", "motion": "static"},
        {"asset_index": 1, "start_seconds": 5.0, "end_seconds": 10.0, "title": "B", "motion": "static"},
    ]
    aligned, count = align_scene_timeline_to_silence(timeline, [1.0, 9.0], 10.0)

    assert count == 0
    assert aligned == timeline


def test_animated_captions_have_stable_layout_karaoke_and_transitions():
    ass = build_animated_ass("The OTP scam uses a fake bank link.", 8.0, "16:9", "cinematic")

    assert "PlayResX: 1920" in ass
    assert "Alignment" not in ass.split("[Events]")[0] or "Style: Default" in ass
    assert "\\kf" in ass
    assert "\\fad(110,100)" in ass
    assert "\\t(0,140" in ass
    assert "&H006FB6D9" in ass


def test_caption_styles_and_portrait_safe_area():
    ass = build_animated_ass("AI fraud alert. Verify every link.", 6.0, "9:16", "breaking_news")

    assert "PlayResY: 1920" in ass
    assert "MarginV, Encoding" in ass
    assert "220,1" in ass
    assert "&H007777FF" in ass


def test_invalid_caption_style_is_rejected():
    with pytest.raises(ValueError):
        build_animated_ass("A test caption.", 3.0, "16:9", "neon_rainbow")
