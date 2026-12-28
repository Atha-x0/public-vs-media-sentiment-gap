import pytest
from gap_metrics import (
    compute_net_sentiment,
    compute_public_vs_media_gap,
    compute_daily_timeline,
    extract_keywords_by_source,
)


def test_net_sentiment_and_gap_not_enough_data():
    items = (
        [{"platform": "youtube", "sentiment": "positive"} for _ in range(10)]
        + [{"platform": "google_news", "sentiment": "negative"} for _ in range(10)]
    )
    res = compute_public_vs_media_gap(items)
    assert res["youtube_net_sentiment"] == 100.0
    assert res["news_net_sentiment"] == -100.0
    assert res["gap_score"] == "not enough data"


def test_gap_score_with_enough_data():
    yt = [{"platform": "youtube", "sentiment": "positive"} for _ in range(20)] + [
        {"platform": "youtube", "sentiment": "negative"} for _ in range(10)
    ]
    news = [{"platform": "google_news", "sentiment": "positive"} for _ in range(15)] + [
        {"platform": "google_news", "sentiment": "negative"} for _ in range(15)
    ]
    res = compute_public_vs_media_gap(yt + news)
    # YouTube: (20/30 - 10/30)*100 = 33.33; News: 0.0 -> gap = 33.33
    assert res["youtube_net_sentiment"] == 33.33
    assert res["news_net_sentiment"] == 0.0
    assert res["gap_score"] == 33.33


def test_daily_timeline_flags_25_point_shift_with_min_20_items():
    day1 = [
        {"platform": "youtube", "sentiment": "positive", "created_at": "2026-12-20T10:00:00Z"}
        for _ in range(20)
    ]
    day2 = [
        {"platform": "youtube", "sentiment": "negative", "created_at": "2026-12-21T10:00:00Z"}
        for _ in range(19)
    ] + [
        {
            "platform": "google_news",
            "sentiment": "negative",
            "text": "Market drops sharply",
            "created_at": "2026-12-21T12:00:00Z",
        }
    ]
    timeline = compute_daily_timeline(day1 + day2)
    assert len(timeline) == 2
    assert timeline[0]["flagged"] is False
    assert timeline[1]["flagged"] is True
    assert timeline[1]["shift"] == -200.0
    assert timeline[1]["headlines"] == ["Market drops sharply"]


def test_keywords_separately_for_youtube_and_news():
    items = [
        {"platform": "youtube", "text": "great cricket match"},
        {"platform": "youtube", "text": "cricket fans happy"},
        {"platform": "google_news", "text": "economy budget report"},
    ]
    kw = extract_keywords_by_source(items, top_n=5)
    yt_words = [x["keyword"] for x in kw["youtube"]]
    news_words = [x["keyword"] for x in kw["google_news"]]
    assert yt_words[0] == "cricket"
    assert "budget" in news_words
    assert "budget" not in yt_words
