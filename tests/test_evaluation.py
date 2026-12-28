from database.db_manager import DatabaseManager
from evaluation import (
    compute_eval_report,
    get_validation_badge,
    split_by_video,
    tune_threshold,
)


def test_split_by_video_has_no_leakage_and_stays_fixed():
    items = [
        {"id": "c1", "video_id": "v1"},
        {"id": "c2", "video_id": "v1"},
        {"id": "c3", "video_id": "v2"},
        {"id": "c4", "video_id": "v3"},
        {"id": "c5", "video_id": "v4"},
    ]
    split1 = split_by_video(items, tuning_ratio=0.3, seed=42)
    assert set(split1.keys()) == {"v1", "v2", "v3", "v4"}
    assert "tuning" in split1.values()
    assert "test" in split1.values()

    # Adding a new video must not change existing assignments.
    items2 = items + [{"id": "c6", "video_id": "v5"}]
    split2 = split_by_video(items2, existing_video_splits=split1, tuning_ratio=0.3, seed=99)
    for vid, role in split1.items():
        assert split2[vid] == role
    assert split2["v5"] in {"tuning", "test"}


def test_tune_threshold_uses_only_tuning_rows():
    tuning = [
        {"comment_id": "t1", "label": "SUPPORTS"},
        {"comment_id": "t2", "label": "UNCLEAR"},
    ]
    preds = {
        "t1": {"raw_stance": "SUPPORTS", "stance_confidence": 0.80, "stance_model": "m"},
        "t2": {"raw_stance": "OPPOSES", "stance_confidence": 0.50, "stance_model": "m"},
    }
    res = tune_threshold(tuning, preds, thresholds=[0.40, 0.60, 0.85])
    # At 0.60: t1=SUPPORTS (correct), t2=UNCLEAR (correct) -> 1.0 acc & macro F1 (missing OPPOSES=0)
    assert res["best_threshold"] == 0.60
    assert res["tuning_size"] == 2


def test_eval_report_below_50_says_too_few_to_judge():
    rows = [
        {"comment_id": "a", "label": "SUPPORTS", "language": "en_or_roman", "text": "Yes"},
        {"comment_id": "b", "label": "OPPOSES", "language": "devanagari", "text": "नहीं"},
        {"comment_id": "c", "label": "UNCLEAR", "language": "en_or_roman", "text": "maybe"},
    ]
    preds = {
        "a": {"raw_stance": "SUPPORTS", "stance_confidence": 0.90, "stance_model": "m"},
        "b": {"raw_stance": "SUPPORTS", "stance_confidence": 0.85, "stance_model": "m"},
        "c": {"raw_stance": "OPPOSES", "stance_confidence": 0.40, "stance_model": "m"},  # -> UNCLEAR at 0.5
    }
    report = compute_eval_report(rows, preds, threshold=0.50)
    assert report["test_size"] == 3
    assert report["status"] == "too few to judge"
    assert "too few to judge" in report["message"]
    assert report["accuracy"] == 0.6667
    assert report["unclear_count"] == 1
    assert report["unclear_share"] == 0.3333
    assert len(report["wrong_predictions"]) == 1
    assert report["wrong_predictions"][0]["comment_id"] == "b"
    assert "devanagari" in report["by_language"]
    assert "en_or_roman" in report["by_language"]


def test_validation_badge_rules():
    assert get_validation_badge(0, None) == "unvalidated"
    assert get_validation_badge(49, 0.95) == "unvalidated"
    # At 50+, show measured accuracy even if low.
    assert get_validation_badge(50, 0.32) == "validated (test accuracy: 32.0%, n=50)"


def test_db_label_save_undo_and_no_prediction_leak(tmp_path):
    db = DatabaseManager(str(tmp_path / "eval.db"))
    db.initialize_database()
    db.store_analysis_results(
        "EVM",
        [
            {
                "id": "c1",
                "platform": "youtube",
                "url": "https://www.youtube.com/watch?v=vid1",
                "video_title": "Video 1",
                "text": "Comment one",
                "stance": "SUPPORTS",
                "stance_confidence": 0.99,
            },
            {
                "id": "c2",
                "platform": "youtube",
                "url": "https://www.youtube.com/watch?v=vid2",
                "video_title": "Video 2",
                "text": "Comment two",
                "stance": "OPPOSES",
                "stance_confidence": 0.88,
            },
        ],
    )
    sync_stats = db.sync_eval_items_from_analyses()
    assert sync_stats["inserted"] == 2
    assert sync_stats["total_videos"] == 2

    nxt = db.get_next_unlabelled_item("EVMs are trustworthy.")
    assert nxt is not None
    assert "stance" not in nxt
    assert "stance_confidence" not in nxt

    db.save_stance_label(nxt["comment_id"], "EVMs are trustworthy.", "SUPPORTS")
    prog = db.get_eval_progress("EVMs are trustworthy.")
    assert prog["tuning_labelled"] + prog["test_labelled"] == 1

    undone = db.undo_last_stance_label("EVMs are trustworthy.")
    assert undone["comment_id"] == nxt["comment_id"]
    prog2 = db.get_eval_progress("EVMs are trustworthy.")
    assert prog2["tuning_labelled"] + prog2["test_labelled"] == 0
