from app.media_models import MEDIA_MODELS, list_media_models


def test_catalog_contains_multiple_media_categories():
    categories = {item["category"] for item in MEDIA_MODELS}
    assert {"video_generation", "image_generation", "speech_to_text", "text_to_speech"} <= categories


def test_catalog_marks_itself_as_metadata_only():
    result = list_media_models()
    assert result["catalogue_only"] is True
    assert result["downloaded_or_ready"] is False
    assert result["count"] == len(MEDIA_MODELS)


def test_commercial_filter_excludes_conditional_and_review_required_models():
    result = list_media_models(commercial_only=True)
    assert result["models"]
    assert all(item["commercial_use"] == "allowed_subject_to_license" for item in result["models"])


def test_category_filter_returns_only_requested_category():
    result = list_media_models(category="video_generation")
    assert result["models"]
    assert all(item["category"] == "video_generation" for item in result["models"])
