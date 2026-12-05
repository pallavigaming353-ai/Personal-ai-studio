import pytest

from app.scene_planner import build_scene_plan


def test_scene_plan_is_deterministic_and_includes_visual_direction():
    script = (
        "A suspicious WhatsApp message arrives with an urgent KYC warning. "
        "The link opens a fake banking page. The victim enters an OTP. "
        "Money is then transferred from the account."
    )
    first = build_scene_plan(script, visual_count=3)
    second = build_scene_plan(script, visual_count=3)

    assert first == second
    assert first["planner"] == "deterministic_v1"
    assert first["scene_count"] == 3
    assert first["scenes"][0]["asset_index"] == 0
    assert "smartphone" in first["scenes"][0]["visual_direction"].lower()
    assert all(scene["narration_excerpt"] for scene in first["scenes"])


def test_scene_plan_without_images_chooses_reasonable_scene_count():
    plan = build_scene_plan(" ".join(["Investigation reveals a new detail."] * 30))
    assert 1 <= plan["scene_count"] <= 20
    assert all(scene["asset_index"] is None for scene in plan["scenes"])


@pytest.mark.parametrize("script,count", [("", 0), ("valid script", -1), ("valid script", 21)])
def test_scene_plan_rejects_invalid_inputs(script, count):
    with pytest.raises(ValueError):
        build_scene_plan(script, visual_count=count)


def test_scene_plan_caps_script_length():
    with pytest.raises(ValueError):
        build_scene_plan("x" * 100001)
