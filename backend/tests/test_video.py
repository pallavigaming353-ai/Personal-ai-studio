from app.video import build_estimated_subtitles


def test_estimated_subtitles_cover_audio_duration():
    result = build_estimated_subtitles("First sentence. Second sentence.", 10)
    assert "00:00:00,000 -->" in result
    assert "00:00:10,000" in result
    assert "First sentence." in result
    assert "Second sentence." in result


def test_estimated_subtitles_split_long_text():
    result = build_estimated_subtitles(" ".join(f"word{i}" for i in range(30)), 15)
    cue_text = [line for line in result.splitlines() if line and not line.isdigit() and "-->" not in line]
    assert all(len(line.split()) <= 12 for line in cue_text)


def test_empty_script_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        build_estimated_subtitles("   ", 10)



def test_canvas_presets_cover_landscape_portrait_and_square():
    from app.video import _canvas_for_aspect_ratio

    assert _canvas_for_aspect_ratio("16:9")[:2] == (1920, 1080)
    assert _canvas_for_aspect_ratio("9:16")[:2] == (1080, 1920)
    assert _canvas_for_aspect_ratio("1:1")[:2] == (1080, 1080)


def test_invalid_canvas_preset_is_rejected():
    import pytest
    from fastapi import HTTPException
    from app.video import _canvas_for_aspect_ratio

    with pytest.raises(HTTPException) as error:
        _canvas_for_aspect_ratio("4:3")
    assert error.value.status_code == 422


def test_visual_asset_validation_rejects_unsupported_files():
    import pytest
    from fastapi import HTTPException
    from app.video import _validate_visual_assets

    with pytest.raises(HTTPException) as error:
        _validate_visual_assets([(b"data", "payload.svg")])
    assert error.value.status_code == 415


def test_visual_asset_validation_rejects_oversized_files():
    import pytest
    from fastapi import HTTPException
    from app.video import MAX_VISUAL_BYTES, _validate_visual_assets

    with pytest.raises(HTTPException) as error:
        _validate_visual_assets([(b"x" * (MAX_VISUAL_BYTES + 1), "scene.jpg")])
    assert error.value.status_code == 413
