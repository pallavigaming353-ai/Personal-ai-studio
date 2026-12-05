from __future__ import annotations

import json
import math
from typing import Any

from fastapi import HTTPException

ALLOWED_MOTIONS = {"slow_zoom", "pan_left", "pan_right", "static"}
ALLOWED_GRAPHICS = {"none", "notification", "message_reveal", "evidence_highlight", "data_chart"}
ALLOWED_TRANSITIONS = {"cut", "fade", "wipeleft", "dissolve"}
MAX_SCENES = 20


def build_scene_timeline(
    raw_timeline: str | None,
    visual_count: int,
    audio_duration: float,
) -> list[dict[str, Any]]:
    """Validate a user-authored visual timeline and resolve exact scene intervals."""
    if not raw_timeline:
        if visual_count == 0:
            return []
        segment = audio_duration / visual_count
        return [
            {
                "asset_index": index,
                "start_seconds": round(index * segment, 3),
                "end_seconds": round(audio_duration if index == visual_count - 1 else (index + 1) * segment, 3),
                "title": "",
                "motion": "slow_zoom",
            }
            for index in range(visual_count)
        ]

    try:
        entries = json.loads(raw_timeline)
    except (TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Scene timeline must be valid JSON.") from exc
    if not isinstance(entries, list) or not entries or len(entries) > MAX_SCENES:
        raise HTTPException(status_code=422, detail=f"Scene timeline must contain 1 to {MAX_SCENES} scenes.")
    if visual_count == 0:
        raise HTTPException(status_code=422, detail="Upload scene images before submitting a visual timeline.")

    resolved: list[dict[str, Any]] = []
    cursor = 0.0
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise HTTPException(status_code=422, detail=f"Scene {index + 1} must be an object.")
        asset_index = entry.get("asset_index")
        if isinstance(asset_index, bool) or not isinstance(asset_index, int) or not 0 <= asset_index < visual_count:
            raise HTTPException(status_code=422, detail=f"Scene {index + 1} refers to an unavailable image.")
        motion = entry.get("motion", "slow_zoom")
        if not isinstance(motion, str) or motion not in ALLOWED_MOTIONS:
            raise HTTPException(status_code=422, detail=f"Scene {index + 1} has an unsupported motion preset.")
        graphic = entry.get("graphic", "none")
        if not isinstance(graphic, str) or graphic not in ALLOWED_GRAPHICS:
            raise HTTPException(status_code=422, detail=f"Scene {index + 1} has an unsupported motion-graphic preset.")
        transition = entry.get("transition", "cut")
        if not isinstance(transition, str) or transition not in ALLOWED_TRANSITIONS:
            raise HTTPException(status_code=422, detail=f"Scene {index + 1} has an unsupported transition preset.")
        title = entry.get("title", "")
        if not isinstance(title, str) or len(title) > 100:
            raise HTTPException(status_code=422, detail=f"Scene {index + 1} heading must be 100 characters or fewer.")
        raw_duration = entry.get("duration_seconds")
        is_last = index == len(entries) - 1
        if raw_duration is None and is_last:
            scene_duration = audio_duration - cursor
        elif isinstance(raw_duration, bool) or not isinstance(raw_duration, (int, float)):
            raise HTTPException(status_code=422, detail=f"Scene {index + 1} needs a positive duration in seconds.")
        else:
            scene_duration = float(raw_duration)
        if not math.isfinite(scene_duration) or scene_duration <= 0 or scene_duration > audio_duration:
            raise HTTPException(status_code=422, detail=f"Scene {index + 1} duration must be positive and fit inside the narration.")
        end = cursor + scene_duration
        if end > audio_duration + 0.25:
            raise HTTPException(status_code=422, detail="Scene durations exceed the narration duration.")
        resolved_scene = {
                "asset_index": asset_index,
                "start_seconds": round(cursor, 3),
                "end_seconds": round(min(end, audio_duration), 3),
                "title": title.strip(),
                "motion": motion,
                "graphic": graphic,
            }
        if transition != "cut":
            resolved_scene["transition"] = transition
        resolved.append(resolved_scene)
        cursor = end

    if abs(cursor - audio_duration) > 0.25:
        raise HTTPException(
            status_code=422,
            detail=f"Scene timeline covers {cursor:.2f}s but narration is {audio_duration:.2f}s. Leave the final scene duration blank to fill the remaining time.",
        )
    resolved[-1]["end_seconds"] = round(audio_duration, 3)
    return resolved
