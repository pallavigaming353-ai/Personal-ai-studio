from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_scene_assets_endpoint_returns_original_png_graphics():
    response = client.post(
        "/api/documentary/scene-assets",
        json={
            "scenes": [
                {
                    "title": "Suspicious message",
                    "visual_direction": "Close-up of a suspicious message on a smartphone",
                },
                {
                    "title": "Transaction flow",
                    "visual_direction": "Banking or UPI interface with a transaction flow",
                },
            ]
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["generator"] == "astra_procedural_graphics_v1"
    assert len(payload["assets"]) == 2
    assert payload["assets"][0]["base64"]
    assert payload["assets"][0]["label"].startswith("Illustrative graphic")


def test_scene_assets_endpoint_rejects_too_many_scenes():
    response = client.post(
        "/api/documentary/scene-assets",
        json={
            "scenes": [
                {"title": "Scene", "visual_direction": "A neutral documentary graphic"}
                for _ in range(21)
            ]
        },
    )
    assert response.status_code == 422
