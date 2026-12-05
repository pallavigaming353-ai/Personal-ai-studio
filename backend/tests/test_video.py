import json

import pytest
from fastapi import HTTPException

from app.scene_timeline import build_scene_timeline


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
        },
        {
            "asset_index": 1,
            "start_seconds": 4.0,
            "end_seconds": 11.5,
            "title": "The investigation",
            "motion": "pan_left",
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
