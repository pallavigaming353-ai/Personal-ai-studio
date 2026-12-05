from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_scene_plan_endpoint_returns_editable_scene_suggestions():
    response = client.post(
        "/api/documentary/scene-plan",
        json={
            "script": (
                "A suspicious WhatsApp message arrives. "
                "The link opens a fake banking page. "
                "The victim enters an OTP."
            ),
            "visual_count": 2,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["planner"] == "deterministic_v1"
    assert payload["scene_count"] == 2
    assert payload["scenes"][0]["asset_index"] == 0
    assert payload["scenes"][1]["asset_index"] == 1
    assert payload["scenes"][0]["visual_direction"]


def test_scene_plan_endpoint_validates_visual_count():
    response = client.post(
        "/api/documentary/scene-plan",
        json={"script": "A valid sentence.", "visual_count": 21},
    )
    assert response.status_code == 422
