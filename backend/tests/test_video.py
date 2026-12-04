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
