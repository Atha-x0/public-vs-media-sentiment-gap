import time
import app1


def _reset_job():
    with app1._analysis_lock:
        app1._analysis_job.update(
            {
                "running": False,
                "stage": "idle",
                "topic": None,
                "claim": None,
                "days": 30,
                "started_at": None,
                "finished_at": None,
                "error": None,
                "result": None,
            }
        )


def test_duplicate_run_returns_409():
    _reset_job()
    with app1._analysis_lock:
        app1._analysis_job["running"] = True
        app1._analysis_job["stage"] = "collecting"
        app1._analysis_job["topic"] = "EVM"

    client = app1.app.test_client()
    resp = client.post("/api/search", json={"topic": "Budget", "claim": "The new budget will help students.", "days": 30})
    assert resp.status_code == 409
    assert "already running" in resp.get_json()["error"].lower()
    _reset_job()


def test_worker_stage_transitions_and_completion(monkeypatch):
    _reset_job()
    seen_stages = []

    original_set = app1._set_job_stage

    def spy_set(stage, **extra):
        seen_stages.append(stage)
        return original_set(stage, **extra)

    monkeypatch.setattr(app1, "_set_job_stage", spy_set)
    monkeypatch.setattr(app1.collector, "collect_all_platforms", lambda topic, days=30: [
        {"id": "1", "platform": "youtube", "text": "Good policy", "created_at": "2026-12-25T10:00:00Z", "url": "https://www.youtube.com/watch?v=abc"}
    ])
    monkeypatch.setattr(app1.analyzer, "filter_duplicates_and_spam", lambda items: (items, {"spam_removed": 0, "duplicates_removed": 0, "total_removed": 0}))
    monkeypatch.setattr(app1.analyzer, "analyze_bulk", lambda items: [
        {**x, "sentiment": "positive", "confidence": 0.9, "model_name": "test"} for x in items
    ])
    monkeypatch.setattr(app1.visualizer, "generate_all_visualizations", lambda items: {})
    monkeypatch.setattr(app1.db_manager, "store_analysis_results", lambda topic, res: None)

    class FakeStance:
        def predict_batch(self, items, claim=""):
            return [{**x, "stance": "SUPPORTS", "stance_confidence": 0.85} for x in items]

    app1.app.stance_detector = FakeStance()

    app1._run_analysis_worker("Budget", "Budget helps", 30)
    assert seen_stages == ["collecting", "filtering", "classifying", "done"]
    assert app1._analysis_job["running"] is False
    assert app1._analysis_job["stage"] == "done"
    assert app1._analysis_job["result"]["total_posts"] == 1
    _reset_job()


def test_worker_error_sets_error_stage_and_releases_lock(monkeypatch):
    _reset_job()

    def boom(topic, days=30):
        raise RuntimeError("Upstream timeout")

    monkeypatch.setattr(app1.collector, "collect_all_platforms", boom)
    app1._run_analysis_worker("Budget", "Budget helps", 30)
    assert app1._analysis_job["running"] is False
    assert app1._analysis_job["stage"] == "error"
    assert "Upstream timeout" in app1._analysis_job["error"]
    _reset_job()


def test_safe_error_message_redacts_api_key(monkeypatch):
    monkeypatch.setenv("YOUTUBE_API_KEY", "SECRET_KEY_12345")
    msg = app1._safe_error_message(RuntimeError("Failed with key SECRET_KEY_12345"))
    assert "SECRET_KEY_12345" not in msg
    assert "[REDACTED]" in msg
