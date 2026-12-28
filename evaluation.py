"""Evaluation helpers for by-video splitting, threshold tuning, and test metrics."""

from collections import defaultdict
import random
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

STANCE_LABELS = ["SUPPORTS", "OPPOSES", "UNCLEAR"]
VALID_STORED_LABELS = {"SUPPORTS", "OPPOSES", "UNCLEAR", "SKIP"}
MIN_TEST_LABELS_FOR_VALIDATION = 50
DEFAULT_THRESHOLDS = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


def extract_video_id(item: Dict[str, Any]) -> str:
    """Extract a stable video_id from an item's video_id or YouTube URL."""
    vid = (item.get("video_id") or "").strip()
    if vid:
        return vid
    url = (item.get("url") or "").strip()
    if url:
        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
        if parsed.path and parsed.path.strip("/"):
            return parsed.path.strip("/").split("/")[-1]
    return f"unknown:{item.get('id', 'item')}"


def detect_language(text: str) -> str:
    """Lightweight script-based language tag for evaluation breakdowns."""
    s = (text or "").strip()
    if re.search(r"[\u0C00-\u0C7F]", s):
        return "te"
    if re.search(r"[\u0900-\u097F]", s):
        return "devanagari"
    if re.search(r"[\u0B80-\u0BFF]", s):
        return "ta"
    if re.search(r"[\u0980-\u09FF]", s):
        return "bn"
    if re.search(r"[\u0C80-\u0CFF]", s):
        return "kn"
    if re.search(r"[a-zA-Z]", s):
        return "en_or_roman"
    return "other"


def split_by_video(
    items: List[Dict[str, Any]],
    existing_video_splits: Optional[Dict[str, str]] = None,
    tuning_ratio: float = 0.3,
    seed: int = 42,
) -> Dict[str, str]:
    """Assign each video_id deterministically to 'tuning' or 'test'.

    Existing assignments in ``existing_video_splits`` are preserved verbatim so
    the split stays fixed once created.
    """
    assignments: Dict[str, str] = dict(existing_video_splits or {})
    new_videos = sorted(
        {extract_video_id(item) for item in items} - set(assignments.keys())
    )
    if not new_videos:
        return assignments

    rng = random.Random(seed)
    rng.shuffle(new_videos)

    # Compute target tuning count across new videos while guaranteeing test gets
    # at least one video when there are 2+ new videos and no existing test split.
    n_new = len(new_videos)
    has_existing_test = any(v == "test" for v in assignments.values())
    has_existing_tuning = any(v == "tuning" for v in assignments.values())

    if n_new == 1:
        if has_existing_test and not has_existing_tuning:
            assignments[new_videos[0]] = "tuning"
        else:
            assignments[new_videos[0]] = "test"
        return assignments

    n_tuning = max(1, round(n_new * tuning_ratio)) if not has_existing_tuning else round(n_new * tuning_ratio)
    if not has_existing_test and n_tuning >= n_new:
        n_tuning = n_new - 1

    for idx, vid in enumerate(new_videos):
        assignments[vid] = "tuning" if idx < n_tuning else "test"

    return assignments


def apply_confidence_threshold(pred: Dict[str, Any], threshold: float) -> str:
    """Apply a confidence threshold to a raw prediction dict."""
    raw_stance = (pred.get("raw_stance") or pred.get("stance") or "UNCLEAR").upper()
    if raw_stance not in STANCE_LABELS:
        return "UNCLEAR"
    # Pre-filtered items are always UNCLEAR regardless of confidence.
    if pred.get("stance_model") == "pre_filter_unclear":
        return "UNCLEAR"
    conf = float(pred.get("stance_confidence", 0.0))
    if conf < threshold or raw_stance == "UNCLEAR":
        return "UNCLEAR"
    return raw_stance


def tune_threshold(
    tuning_rows: List[Dict[str, Any]],
    predictions_by_id: Dict[str, Dict[str, Any]],
    thresholds: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Select the confidence threshold on tuning rows only."""
    usable = [
        r for r in tuning_rows
        if (r.get("label") or "").upper() in STANCE_LABELS
        and r.get("comment_id") in predictions_by_id
    ]
    if not usable:
        return {
            "best_threshold": 0.45,
            "tuning_size": 0,
            "tuning_macro_f1": None,
            "tuning_accuracy": None,
            "note": "No labelled tuning items available; using default threshold 0.45.",
        }

    candidates = thresholds or DEFAULT_THRESHOLDS
    y_true = [r["label"].upper() for r in usable]

    best_thr = candidates[0]
    best_key: Tuple[float, float] = (-1.0, -1.0)
    best_acc = 0.0
    best_f1 = 0.0

    for thr in candidates:
        y_pred = [apply_confidence_threshold(predictions_by_id[r["comment_id"]], thr) for r in usable]
        macro_f1 = float(f1_score(y_true, y_pred, labels=STANCE_LABELS, average="macro", zero_division=0))
        acc = float(accuracy_score(y_true, y_pred))
        key = (round(macro_f1, 6), round(acc, 6))
        if key > best_key:
            best_key = key
            best_thr = thr
            best_f1 = macro_f1
            best_acc = acc

    return {
        "best_threshold": best_thr,
        "tuning_size": len(usable),
        "tuning_macro_f1": round(best_f1, 4),
        "tuning_accuracy": round(best_acc, 4),
        "note": "Threshold selected on tuning split only.",
    }


def compute_eval_report(
    test_rows: List[Dict[str, Any]],
    predictions_by_id: Dict[str, Dict[str, Any]],
    threshold: float,
) -> Dict[str, Any]:
    """Compute evaluation metrics on the held-out test split only."""
    usable = [
        r for r in test_rows
        if (r.get("label") or "").upper() in STANCE_LABELS
        and r.get("comment_id") in predictions_by_id
    ]
    n = len(usable)
    if n == 0:
        return {
            "test_size": 0,
            "status": "too few to judge",
            "message": "No labelled test items yet (need at least 50 to judge).",
            "threshold_used": threshold,
            "accuracy": None,
            "macro_f1": None,
            "confusion_matrix": None,
            "confusion_labels": STANCE_LABELS,
            "unclear_share": None,
            "unclear_count": 0,
            "by_language": {},
            "wrong_predictions": [],
        }

    y_true = [r["label"].upper() for r in usable]
    y_pred = [apply_confidence_threshold(predictions_by_id[r["comment_id"]], threshold) for r in usable]
    confs = [float(predictions_by_id[r["comment_id"]].get("stance_confidence", 0.0)) for r in usable]

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=STANCE_LABELS, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=STANCE_LABELS).tolist()
    unclear_count = sum(1 for p in y_pred if p == "UNCLEAR")
    unclear_share = unclear_count / n

    # Per-language breakdown
    lang_groups: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(usable):
        lang = (r.get("language") or "").strip() or detect_language(r.get("text", ""))
        lang_groups[lang].append(idx)

    by_language: Dict[str, Dict[str, Any]] = {}
    for lang, idxs in sorted(lang_groups.items()):
        lt = [y_true[i] for i in idxs]
        lp = [y_pred[i] for i in idxs]
        by_language[lang] = {
            "count": len(idxs),
            "accuracy": round(float(accuracy_score(lt, lp)), 4),
            "macro_f1": round(float(f1_score(lt, lp, labels=STANCE_LABELS, average="macro", zero_division=0)), 4),
            "unclear_count": sum(1 for p in lp if p == "UNCLEAR"),
        }

    wrong_predictions = []
    for i, r in enumerate(usable):
        if y_pred[i] != y_true[i]:
            wrong_predictions.append(
                {
                    "comment_id": r["comment_id"],
                    "video_title": r.get("video_title", ""),
                    "language": (r.get("language") or "").strip() or detect_language(r.get("text", "")),
                    "true_label": y_true[i],
                    "predicted_label": y_pred[i],
                    "confidence": round(confs[i], 4),
                    "text": r.get("text", ""),
                }
            )

    status = "ok" if n >= MIN_TEST_LABELS_FOR_VALIDATION else "too few to judge"
    message = (
        f"Evaluated on {n} held-out test comments."
        if n >= MIN_TEST_LABELS_FOR_VALIDATION
        else f"too few to judge ({n}/{MIN_TEST_LABELS_FOR_VALIDATION} test labels)"
    )

    return {
        "test_size": n,
        "status": status,
        "message": message,
        "threshold_used": threshold,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "confusion_labels": STANCE_LABELS,
        "unclear_count": unclear_count,
        "unclear_share": round(unclear_share, 4),
        "by_language": by_language,
        "wrong_predictions": wrong_predictions,
    }


def get_validation_badge(test_count: int, test_accuracy: Optional[float]) -> str:
    """Return validation status label for verdicts.

    Always 'unvalidated' until the test split has at least 50 labels; after
    that, includes the measured accuracy even if it is low.
    """
    if test_count < MIN_TEST_LABELS_FOR_VALIDATION or test_accuracy is None:
        return "unvalidated"
    return f"validated (test accuracy: {test_accuracy * 100:.1f}%, n={test_count})"
