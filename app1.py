from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import io
import json
import logging
import threading
from datetime import datetime, timedelta
import pandas as pd
from dotenv import load_dotenv
from social_media_collector import SocialMediaCollector
from analyzer import SentimentAnalyzer
from visualizer import DataVisualizer
from database.db_manager import DatabaseManager
from config import REFRESH_INTERVAL_SECONDS, VIDEO_SEARCH_INTERVAL_SECONDS
from evaluation import compute_eval_report, get_validation_badge, tune_threshold
from gap_metrics import (
    build_summary,
    compute_public_vs_media_gap as _compute_public_vs_media_gap,
    compute_daily_timeline,
    compute_decision_verdict,
    extract_keywords_by_source,
    mark_uncertain_predictions,
)

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'your-secret-key-here')
CORS(app)

# Initialize components
collector = SocialMediaCollector()
analyzer = SentimentAnalyzer()
visualizer = DataVisualizer()
db_manager = DatabaseManager()
db_manager.initialize_database()
_eval_summary_cache = {}

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.route('/')
def index():
    """Main page of the application"""
    return render_template('index.html')

_analysis_lock = threading.Lock()
_analysis_job = {
    'running': False,
    'stage': 'idle',
    'topic': None,
    'claim': None,
    'days': 30,
    'started_at': None,
    'finished_at': None,
    'error': None,
    'result': None,
}


def _safe_error_message(exc: Exception) -> str:
    """Format an error message while ensuring API keys/secrets are never exposed."""
    msg = str(exc)
    for env_key in ('YOUTUBE_API_KEY', 'FLASK_SECRET_KEY', 'GEMINI_API_KEY'):
        val = os.getenv(env_key)
        if val and val in msg:
            msg = msg.replace(val, '[REDACTED]')
    return msg


def _set_job_stage(stage: str, **extra):
    with _analysis_lock:
        _analysis_job['stage'] = stage
        _analysis_job.update(extra)


def _run_analysis_worker(topic: str, claim: str, days: int):
    """Single background worker executing collecting -> filtering -> classifying -> done."""
    try:
        # Stage 1: collecting
        _set_job_stage('collecting')
        logger.info(f"[collecting] topic={topic!r} (last {days} days)")
        collected_data = collector.collect_all_platforms(topic, days=days)

        # Stage 2: filtering (dedup/spam before heavy classification)
        _set_job_stage('filtering')
        logger.info(f"[filtering] raw collected items={len(collected_data)}")
        capped_data = collected_data[:120]
        filtered_input, filter_stats = analyzer.filter_duplicates_and_spam(capped_data)

        # Stage 3: classifying (sentiment + stance + themes)
        _set_job_stage('classifying')
        logger.info(f"[classifying] filtered items={len(filtered_input)}")
        sentiment_results = analyzer.analyze_bulk(filtered_input)
        uncertain_count = mark_uncertain_predictions(sentiment_results)

        db_manager.store_analysis_results(topic, sentiment_results)
        visualizations = visualizer.generate_all_visualizations(sentiment_results)

        from stance_detector import StanceDetector, compute_stance_verdict
        if not hasattr(app, 'stance_detector'):
            app.stance_detector = StanceDetector()
        stance_results = app.stance_detector.predict_batch(sentiment_results[:60], claim=claim)
        cached_eval = _eval_summary_cache.get(claim, {})
        val_status = get_validation_badge(
            cached_eval.get('test_size', 0),
            cached_eval.get('accuracy'),
        )
        decision_panel = compute_stance_verdict(
            stance_results,
            claim=claim,
            validation_status=val_status,
        )
        summary = build_summary(sentiment_results)
        summary['decision_panel'] = decision_panel
        sample_items = [
            {
                'platform': r.get('platform', ''),
                'text': r.get('text', ''),
                'sentiment': r.get('sentiment', 'neutral'),
                'confidence': r.get('confidence', 0.0),
                'model_name': r.get('model_name', ''),
                'created_at': r.get('created_at', ''),
                'url': r.get('url', ''),
            }
            for r in sentiment_results[:60]
        ]
        response = {
            'topic': topic,
            'timestamp': datetime.now().isoformat(),
            'total_posts': summary['total_posts'],
            'filtering': filter_stats,
            'warnings': collector.last_warnings,
            'sentiment_gap': summary['sentiment_gap'],
            'decision_panel': summary['decision_panel'],
            'uncertain_count': uncertain_count,
            'daily_timeline': summary['daily_timeline'],
            'keywords_by_source': summary['keywords_by_source'],
            'sample_items': sample_items,
            'sentiment_summary': analyzer.get_sentiment_summary(sentiment_results),
            'platform_breakdown': analyzer.get_platform_breakdown(sentiment_results),
            'visualizations': visualizations,
            'average_confidence': analyzer.calculate_accuracy_score(sentiment_results),
            'trending_keywords': analyzer.extract_trending_keywords(collected_data),
            'recommendations': analyzer.generate_recommendations(sentiment_results),
        }

        _set_job_stage(
            'done',
            running=False,
            finished_at=datetime.now().isoformat(),
            error=None,
            result=response,
        )
    except Exception as e:
        safe_msg = _safe_error_message(e)
        logger.error(f"Error in analysis worker: {safe_msg}")
        _set_job_stage(
            'error',
            running=False,
            finished_at=datetime.now().isoformat(),
            error=safe_msg,
            result=None,
        )


_STATEMENT_VERBS = {
    "is", "are", "was", "were", "will", "would", "can", "could", "should",
    "must", "may", "might", "has", "have", "had", "does", "do", "did",
    "grow", "replace", "help", "harm", "improve", "work", "fail", "cause",
    "है", "हैं", "था", "होगा", "होगी", "आहे", "आहेत", "होईल",
}


def _validate_claim_statement(claim: str, topic: str):
    words = [w.strip(".,!?\"'").lower() for w in claim.split() if w.strip(".,!?\"'")]
    if len(words) < 3 or (claim.strip().lower() == topic.strip().lower() and not any(w in _STATEMENT_VERBS for w in words)):
        return (
            "Please enter a full statement claim (for example: "
            "'AI will replace most software developers within 5 years.' or 'EVMs are trustworthy.')."
        )
    if not any(w in _STATEMENT_VERBS for w in words):
        return (
            "Claim must be a full statement, not just a topic phrase (for example: "
            "'AI will replace most software developers within 5 years.' or 'EVMs are trustworthy.')."
        )
    return None


@app.route('/api/search', methods=['POST'])
def search_topic():
    """Start topic analysis in a single background worker; blocks duplicate runs."""
    data = request.get_json(silent=True) or {}
    topic = (data.get('topic') or '').strip()
    claim = (data.get('claim') or '').strip()
    try:
        days = int(data.get('days', 30))
    except (TypeError, ValueError):
        days = 30
    if days not in (7, 30, 90):
        days = 30

    if not topic:
        return jsonify({'error': 'Topic is required'}), 400
    if not claim:
        return jsonify({
            'error': "Please enter a full statement claim (for example: 'AI will replace most software developers within 5 years.')."
        }), 400
    claim_err = _validate_claim_statement(claim, topic)
    if claim_err:
        return jsonify({'error': claim_err}), 400

    with _analysis_lock:
        if _analysis_job['running']:
            return jsonify({
                'error': 'An analysis is already running. Please wait for it to finish.',
                'stage': _analysis_job['stage'],
                'topic': _analysis_job['topic'],
            }), 409
        _analysis_job.update({
            'running': True,
            'stage': 'collecting',
            'topic': topic,
            'claim': claim,
            'days': days,
            'started_at': datetime.now().isoformat(),
            'finished_at': None,
            'error': None,
            'result': None,
        })

    worker = threading.Thread(target=_run_analysis_worker, args=(topic, claim, days), daemon=True)
    worker.start()
    return jsonify({
        'status': 'started',
        'running': True,
        'stage': 'collecting',
        'topic': topic,
        'claim': claim,
    }), 202


@app.route('/api/search/status', methods=['GET'])
def search_status():
    """Return current background analysis progress, error, or completed result."""
    with _analysis_lock:
        return jsonify(dict(_analysis_job))

@app.route('/api/history', methods=['GET'])
def get_search_history():
    """Get search history for the user"""
    try:
        history = db_manager.get_search_history()
        return jsonify(history)
    except Exception as e:
        logger.error(f"Error getting search history: {str(e)}")
        return jsonify({'error': 'Failed to fetch search history'}), 500

@app.route('/api/platform-stats', methods=['GET'])
def get_platform_stats():
    """Get statistics for each social media platform"""
    try:
        stats = db_manager.get_platform_statistics()
        return jsonify(stats)
    except Exception as e:
        logger.error(f"Error getting platform stats: {str(e)}")
        return jsonify({'error': 'Failed to fetch platform statistics'}), 500

@app.route('/api/sentiment-trends', methods=['GET'])
def get_sentiment_trends():
    """Get sentiment trends over time"""
    try:
        topic = request.args.get('topic')
        days = int(request.args.get('days', 7))
        
        trends = db_manager.get_sentiment_trends(topic, days)
        return jsonify(trends)
    except Exception as e:
        logger.error(f"Error getting sentiment trends: {str(e)}")
        return jsonify({'error': 'Failed to fetch sentiment trends'}), 500

@app.route('/api/compare', methods=['POST'])
def compare_topics():
    """Compare sentiment between multiple topics"""
    try:
        data = request.get_json()
        topics = data.get('topics', [])
        
        if not topics or len(topics) < 2:
            return jsonify({'error': 'At least 2 topics are required for comparison'}), 400
        
        comparison_results = []
        for topic in topics:
            # Quick analysis for comparison
            collected_data = collector.collect_sample_data(topic)
            sentiment_results = analyzer.analyze_bulk(collected_data)
            
            comparison_results.append({
                'topic': topic,
                'sentiment_summary': analyzer.get_sentiment_summary(sentiment_results),
                'total_posts': len(collected_data)
            })
        
        comparison_viz = visualizer.generate_comparison_visualization(comparison_results)
        
        return jsonify({
            'comparison_results': comparison_results,
            'comparison_visualization': comparison_viz
        })
        
    except Exception as e:
        logger.error(f"Error in compare_topics: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/export', methods=['POST'])
def export_data():
    """Export analysis results to CSV/JSON"""
    try:
        data = request.get_json()
        topic = data.get('topic')
        format_type = data.get('format', 'json')
        
        if not topic:
            return jsonify({'error': 'Topic is required'}), 400
        
        export_data = db_manager.export_analysis_data(topic, format_type)
        
        return jsonify({
            'download_url': export_data['url'],
            'filename': export_data['filename']
        })
        
    except Exception as e:
        logger.error(f"Error exporting data: {str(e)}")
        return jsonify({'error': 'Failed to export data'}), 500

def _compute_public_vs_media_gap(sentiment_results):
    """Compute Public (YouTube) vs Media (Google News) sentiment gap."""
    public_scores = []
    media_scores = []

    for item in sentiment_results:
        source_type = (item.get('source_type') or '').lower()
        platform = (item.get('platform') or '').lower()
        score = item.get('compound_score', item.get('polarity', 0.0))
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0.0

        if source_type == 'public' or platform == 'youtube':
            public_scores.append(score)
        elif source_type == 'media' or platform == 'google_news':
            media_scores.append(score)

    public_avg = round(sum(public_scores) / len(public_scores), 4) if public_scores else None
    media_avg = round(sum(media_scores) / len(media_scores), 4) if media_scores else None

    if public_avg is not None and media_avg is not None:
        gap = round(media_avg - public_avg, 4)
        if abs(gap) < 0.05:
            interpretation = "Aligned (minimal gap between public and media sentiment)"
        elif gap > 0:
            interpretation = "Media is more positive than the public"
        else:
            interpretation = "Public is more positive than the media"
    else:
        gap = None
        interpretation = "Insufficient data from both public and media sources to compute gap"

    return {
        'public_count': len(public_scores),
        'media_count': len(media_scores),
        'public_avg_score': public_avg,
        'media_avg_score': media_avg,
        'sentiment_gap': gap,
        'interpretation': interpretation,
    }


@app.route('/api/upload-csv', methods=['POST'])
def upload_csv():
    """Analyze sentiment and Public vs Media gap from an uploaded CSV file."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part in request'}), 400

        file = request.files['file']
        if not file or not file.filename:
            return jsonify({'error': 'No file selected'}), 400

        content = file.read().decode('utf-8', errors='replace')
        try:
            records, csv_warnings = collector.parse_and_validate_csv(content)
        except ValueError as ve:
            return jsonify({'error': str(ve)}), 400

        raw_results = analyzer.analyze_bulk(records)
        sentiment_results, filter_stats = analyzer.filter_duplicates_and_spam(raw_results)
        sentiment_gap = _compute_public_vs_media_gap(sentiment_results)
        daily_timeline = compute_daily_timeline(sentiment_results)
        keywords_by_source = extract_keywords_by_source(sentiment_results)
        sample_items = [
            {
                'platform': r.get('platform', ''),
                'text': r.get('text', ''),
                'sentiment': r.get('sentiment', 'neutral'),
                'created_at': r.get('created_at', ''),
                'url': r.get('url', ''),
            }
            for r in sentiment_results[:60]
        ]

        return jsonify({
            'filename': file.filename,
            'total_posts': len(sentiment_results),
            'filtering': filter_stats,
            'warnings': csv_warnings,
            'sentiment_gap': sentiment_gap,
            'decision_panel': decision_panel,
            'uncertain_count': uncertain_count,
            'daily_timeline': daily_timeline,
            'keywords_by_source': keywords_by_source,
            'sample_items': sample_items,
            'average_confidence': analyzer.calculate_accuracy_score(sentiment_results),
            'sentiment_summary': analyzer.get_sentiment_summary(sentiment_results),
            'platform_breakdown': analyzer.get_platform_breakdown(sentiment_results),
        })
    except Exception as e:
        logger.error(f"Error in upload_csv: {str(e)}")
        return jsonify({'error': 'Failed to process CSV'}), 500


tracking_state = {
    'running': False,
    'topic': None,
    'last_updated': None,
    'warnings': [],
    'decision_panel': None,
    'items': [],
}
_tracking_stop_event = threading.Event()
_tracking_thread = None


def _run_tracking_cycle(topic: str):
    yt_new, yt_warn = collector.collect_youtube_incremental(
        topic, db_manager, video_search_interval_seconds=VIDEO_SEARCH_INTERVAL_SECONDS
    )
    news_items, news_warn = collector.collect_google_news(topic)
    combined = yt_new + news_items
    if combined:
        raw = analyzer.analyze_bulk(combined)
        filtered, _ = analyzer.filter_duplicates_and_spam(raw)
        mark_uncertain_predictions(filtered)
        tracking_state['items'].extend(filtered)
    gap = _compute_public_vs_media_gap(tracking_state['items'])
    tracking_state['decision_panel'] = compute_decision_verdict(tracking_state['items'], gap)
    tracking_state['warnings'] = yt_warn + news_warn
    tracking_state['last_updated'] = datetime.now().isoformat()


def _tracking_loop(topic: str):
    while not _tracking_stop_event.is_set():
        try:
            _run_tracking_cycle(topic)
        except Exception as e:
            logger.error(f"Tracking cycle error: {str(e)}")
        _tracking_stop_event.wait(REFRESH_INTERVAL_SECONDS)


@app.route('/api/tracking/start', methods=['POST'])
def start_tracking():
    global _tracking_thread
    data = request.get_json() or {}
    topic = (data.get('topic') or '').strip()
    if not topic:
        return jsonify({'error': 'Topic is required'}), 400

    _tracking_stop_event.set()
    if _tracking_thread and _tracking_thread.is_alive():
        _tracking_thread.join(timeout=1)

    _tracking_stop_event.clear()
    tracking_state.update({
        'running': True,
        'topic': topic,
        'last_updated': None,
        'warnings': [],
        'decision_panel': None,
        'items': [],
    })
    _tracking_thread = threading.Thread(target=_tracking_loop, args=(topic,), daemon=True)
    _tracking_thread.start()
    return jsonify({'status': 'started', 'topic': topic, 'refresh_interval_seconds': REFRESH_INTERVAL_SECONDS})


@app.route('/api/tracking/stop', methods=['POST'])
def stop_tracking():
    _tracking_stop_event.set()
    tracking_state['running'] = False
    return jsonify({'status': 'stopped', 'last_updated': tracking_state['last_updated']})


@app.route('/api/tracking/status', methods=['GET'])
def tracking_status():
    return jsonify({
        'running': tracking_state['running'],
        'topic': tracking_state['topic'],
        'last_updated': tracking_state['last_updated'],
        'warnings': tracking_state['warnings'],
        'decision_panel': tracking_state['decision_panel'],
    })


@app.route('/evaluate')
def evaluate_page():
    """Labelling and evaluation page."""
    return render_template('evaluate.html')


@app.route('/api/evaluate/sync', methods=['POST'])
def evaluate_sync():
    """Import stored relevant YouTube comments into eval_items with a fixed by-video split."""
    try:
        data = request.get_json(silent=True) or {}
        topic = (data.get('topic') or '').strip() or None
        stats = db_manager.sync_eval_items_from_analyses(topic=topic)
        topics = db_manager.get_eval_topics()
        return jsonify({**stats, 'topics': topics})
    except Exception as e:
        logger.error(f"Error in evaluate_sync: {str(e)}")
        return jsonify({'error': 'Failed to sync evaluation items'}), 500


@app.route('/api/evaluate/next', methods=['GET'])
def evaluate_next():
    """Return one unlabelled comment for manual labelling (never includes predictions)."""
    claim = (request.args.get('claim') or '').strip()
    topic = (request.args.get('topic') or '').strip() or None
    if not claim:
        return jsonify({'error': 'Claim is required'}), 400
    item = db_manager.get_next_unlabelled_item(claim=claim, topic=topic)
    progress = db_manager.get_eval_progress(claim=claim, topic=topic)
    topics = db_manager.get_eval_topics()
    # Explicitly strip any prediction fields defensively.
    if item:
        for pred_key in ('stance', 'stance_confidence', 'stance_model', 'sentiment', 'confidence'):
            item.pop(pred_key, None)
    return jsonify({'item': item, 'progress': progress, 'topics': topics})


@app.route('/api/evaluate/label', methods=['POST'])
def evaluate_label():
    """Save a manual label for (comment_id, claim)."""
    try:
        data = request.get_json() or {}
        comment_id = (data.get('comment_id') or '').strip()
        claim = (data.get('claim') or '').strip()
        label = (data.get('label') or '').strip().upper()
        if not comment_id or not claim or not label:
            return jsonify({'error': 'comment_id, claim, and label are required'}), 400
        db_manager.save_stance_label(comment_id=comment_id, claim=claim, label=label)
        topic = (data.get('topic') or '').strip() or None
        return jsonify({'saved': True, 'progress': db_manager.get_eval_progress(claim=claim, topic=topic)})
    except ValueError as ve:
        return jsonify({'error': str(ve)}), 400
    except Exception as e:
        logger.error(f"Error in evaluate_label: {str(e)}")
        return jsonify({'error': 'Failed to save label'}), 500


@app.route('/api/evaluate/undo', methods=['POST'])
def evaluate_undo():
    """Undo the most recent manual label for a claim and return that comment."""
    try:
        data = request.get_json() or {}
        claim = (data.get('claim') or '').strip()
        topic = (data.get('topic') or '').strip() or None
        if not claim:
            return jsonify({'error': 'Claim is required'}), 400
        item = db_manager.undo_last_stance_label(claim=claim)
        progress = db_manager.get_eval_progress(claim=claim, topic=topic)
        return jsonify({'item': item, 'progress': progress})
    except Exception as e:
        logger.error(f"Error in evaluate_undo: {str(e)}")
        return jsonify({'error': 'Failed to undo label'}), 500


@app.route('/api/evaluate/report', methods=['POST'])
def evaluate_report():
    """Tune confidence threshold on tuning split only, evaluate on held-out test split only."""
    try:
        data = request.get_json() or {}
        claim = (data.get('claim') or '').strip()
        if not claim:
            return jsonify({'error': 'Claim is required'}), 400

        tuning_rows = db_manager.get_labeled_eval_rows(claim=claim, split='tuning')
        test_rows = db_manager.get_labeled_eval_rows(claim=claim, split='test')

        if not tuning_rows and not test_rows:
            return jsonify({
                'tuning': {
                    'best_threshold': 0.45,
                    'tuning_size': 0,
                    'tuning_macro_f1': None,
                    'tuning_accuracy': None,
                    'note': 'No labelled tuning items yet.',
                },
                'test': {
                    'test_size': 0,
                    'status': 'too few to judge',
                    'message': 'No labelled test items yet (need at least 50 to judge).',
                    'threshold_used': 0.45,
                    'accuracy': None,
                    'macro_f1': None,
                    'confusion_matrix': None,
                    'confusion_labels': ['SUPPORTS', 'OPPOSES', 'UNCLEAR'],
                    'unclear_count': 0,
                    'unclear_share': None,
                    'by_language': {},
                    'wrong_predictions': [],
                },
                'validation_status': get_validation_badge(0, None),
            })

        from stance_detector import StanceDetector
        if not hasattr(app, 'stance_detector'):
            app.stance_detector = StanceDetector()

        all_rows = tuning_rows + test_rows
        raw_preds = app.stance_detector.predict_batch(all_rows, claim=claim, min_conf=0.0)
        preds_by_id = {
            r['comment_id']: {
                'raw_stance': r.get('stance', 'UNCLEAR'),
                'stance_confidence': r.get('stance_confidence', 0.0),
                'stance_model': r.get('stance_model', ''),
            }
            for r in raw_preds
        }

        tuning_info = tune_threshold(tuning_rows, preds_by_id)
        test_report = compute_eval_report(test_rows, preds_by_id, tuning_info['best_threshold'])
        val_status = get_validation_badge(test_report['test_size'], test_report['accuracy'])
        _eval_summary_cache[claim] = {
            'test_size': test_report['test_size'],
            'accuracy': test_report['accuracy'],
            'threshold': tuning_info['best_threshold'],
        }

        return jsonify({
            'claim': claim,
            'tuning': tuning_info,
            'test': test_report,
            'validation_status': val_status,
        })
    except Exception as e:
        logger.error(f"Error in evaluate_report: {str(e)}")
        return jsonify({'error': 'Failed to compute evaluation report'}), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Initialize database
    db_manager.initialize_database()
    
    # Run the application
    app.run(
        host='0.0.0.0',
        port=int(os.getenv('PORT', 5000)),
        debug=os.getenv('FLASK_ENV') == 'development'
    )
