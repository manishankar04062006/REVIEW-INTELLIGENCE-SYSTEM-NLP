
from src.features.aspect_extraction import analyze_review


def test_positive_price_aspect():
    result = analyze_review("This product is excellent and worth the price.")
    assert any(
        item["aspect"] == "price" and item["sentiment"] == "Positive"
        for item in result
    )


def test_negative_quality_aspect():
    result = analyze_review("The lenses get scratched and the build quality is poor.")
    assert any(
        item["aspect"] == "quality" and item["sentiment"] == "Negative"
        for item in result
    )


def test_mixed_headphone_sentiment():
    result = analyze_review("The headphones have clear sound but keep disconnecting.")
    assert any(
        item["aspect"] == "sound" and item["sentiment"] == "Positive"
        for item in result
    )
    assert any(
        item["aspect"] == "connectivity" and item["sentiment"] == "Negative"
        for item in result
    )


def test_empty_review():
    assert analyze_review("") == []
