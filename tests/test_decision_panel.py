from database.db_manager import DatabaseManager
from gap_metrics import (
    compute_decision_verdict,
    compute_net_sentiment,
    mark_uncertain_predictions,
)


def test_uncertain_marking_and_exclusion_from_net_score():
    items = [
        {"platform": "youtube", "sentiment": "positive", "confidence": 0.90},
        {"platform": "youtube", "sentiment": "negative", "confidence": 0.40},  # uncertain
        {"platform": "youtube", "sentiment": "neutral", "confidence": 0.59},   # uncertain
    ]
    uncertain_count = mark_uncertain_predictions(items)
    assert uncertain_count == 2
    assert items[1]["sentiment"] == "uncertain"
    assert items[2]["sentiment"] == "uncertain"
    # Only 1 usable item (positive) -> net = +100.0
    assert compute_net_sentiment(items) == 100.0


def test_decision_verdicts():
    # < 30 usable -> Not enough data
    small = [{"platform": "youtube", "sentiment": "positive", "confidence": 0.9} for _ in range(29)]
    assert compute_decision_verdict(small)["verdict"] == "Not enough data"

    # >= +20 -> Mostly favourable
    fav = [{"platform": "youtube", "sentiment": "positive", "confidence": 0.9} for _ in range(25)] + [
        {"platform": "youtube", "sentiment": "negative", "confidence": 0.9} for _ in range(5)
    ]
    res_fav = compute_decision_verdict(fav, {"gap_score": 15.0})
    assert res_fav["verdict"] == "Mostly favourable"
    assert res_fav["usable_sample_size"] == 30
    assert res_fav["gap_with_news"] == 15.0
    assert len(res_fav["example_comments"]) == 3
    assert "only the collected data" in res_fav["disclaimer"].lower()

    # <= -20 -> Mostly unfavourable
    unfav = [{"platform": "youtube", "sentiment": "negative", "confidence": 0.9} for _ in range(25)] + [
        {"platform": "youtube", "sentiment": "positive", "confidence": 0.9} for _ in range(5)
    ]
    assert compute_decision_verdict(unfav)["verdict"] == "Mostly unfavourable"

    # between -20 and +20 -> Mixed
    mixed = [{"platform": "youtube", "sentiment": "positive", "confidence": 0.9} for _ in range(15)] + [
        {"platform": "youtube", "sentiment": "negative", "confidence": 0.9} for _ in range(15)
    ]
    assert compute_decision_verdict(mixed)["verdict"] == "Mixed"


def test_db_tracked_videos_and_unseen_comments(tmp_path):
    db = DatabaseManager(str(tmp_path / "test.db"))
    db.initialize_database()
    db.save_tracked_videos("ai", ["v1", "v2", "v1"])
    assert set(db.get_tracked_videos("ai")) == {"v1", "v2"}

    db.save_seen_comments("ai", [{"id": "c1", "video_id": "v1", "created_at": "2026-12-24"}])
    seen = db.get_seen_comment_ids("ai")
    assert "c1" in seen
    assert "c2" not in seen
