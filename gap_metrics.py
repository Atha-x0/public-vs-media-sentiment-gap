from collections import Counter, defaultdict
from datetime import datetime
from email.utils import parsedate_to_datetime
import re
from typing import Any, Dict, List, Optional

from config import (
    CONFIDENCE_THRESHOLD,
    MIN_USABLE_COMMENTS,
    VERDICT_FAVOURABLE_THRESHOLD,
    VERDICT_UNFAVOURABLE_THRESHOLD,
)


STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "with", "this", "that", "it", "be", "as", "by", "from",
    "not", "but", "have", "has", "had", "will", "would", "can", "could", "all",
    # Hindi / Devanagari
    "है", "हैं", "था", "थे", "थी", "का", "के", "की", "को", "में", "से", "पर", "और",
    "या", "यह", "वह", "एक", "नहीं", "भी", "तो", "ही", "ने", "कर", "हो", "गया", "गई",
    # Marathi
    "आहे", "आहेत", "होता", "होते", "होती", "च्या", "ला", "मध्ये", "पासून", "वर", "आणि",
    "किंवा", "हा", "ही", "हे", "तो", "ती", "ते", "नाही", "पण", "तर", "केले", "झाले",
    # Hinglish
    "hai", "hain", "tha", "the", "thi", "ka", "ke", "ki", "ko", "mein", "me", "se",
    "par", "aur", "ya", "yeh", "ye", "woh", "wo", "ek", "nahi", "nhi", "bhi", "toh",
    "kya", "kar", "ho", "gaya", "gayi", "bhai", "sir", "ji",
}


def _parse_date(value: Any) -> Optional[str]:
    if not value:
        return None
    s = str(value).strip()
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).strftime("%Y-%m-%d")
    except Exception:
        pass
    try:
        return parsedate_to_datetime(s).strftime("%Y-%m-%d")
    except Exception:
        pass
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return None


def mark_uncertain_predictions(
    items: List[Dict[str, Any]], threshold: float = CONFIDENCE_THRESHOLD
) -> int:
    """Mark items with confidence < threshold as 'uncertain'; return count."""
    uncertain_count = 0
    for item in items:
        conf = float(item.get("confidence", 1.0))
        if conf < threshold:
            item["sentiment"] = "uncertain"
            uncertain_count += 1
    return uncertain_count


def compute_net_sentiment(items: List[Dict[str, Any]]) -> Optional[float]:
    """Net sentiment = positive% - negative%, excluding 'uncertain' items."""
    usable = [x for x in items if (x.get("sentiment") or "").lower() != "uncertain"]
    if not usable:
        return None
    total = len(usable)
    pos = sum(1 for x in usable if (x.get("sentiment") or "").lower() == "positive")
    neg = sum(1 for x in usable if (x.get("sentiment") or "").lower() == "negative")
    pos_pct = (pos / total) * 100.0
    neg_pct = (neg / total) * 100.0
    return round(pos_pct - neg_pct, 2)


def compute_decision_verdict(
    results: List[Dict[str, Any]], gap_info: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Compute decision panel verdict from usable YouTube comments."""
    yt = [
        r for r in results
        if (r.get("platform") or "").lower() == "youtube" or (r.get("source_type") or "").lower() == "public"
    ]
    uncertain_count = sum(1 for r in yt if (r.get("sentiment") or "").lower() == "uncertain")
    usable = [r for r in yt if (r.get("sentiment") or "").lower() != "uncertain"]
    usable_count = len(usable)
    yt_net = compute_net_sentiment(yt)

    news_net = (gap_info or {}).get("news_net_sentiment")
    gap_score = (gap_info or {}).get("gap_score", "not enough data")

    if len(yt) == 0:
        verdict = "Not enough data"
        statement = "No YouTube comments were collected for this topic, so no public sentiment decision can be made."
    elif (uncertain_count / len(yt)) > 0.40:
        verdict = "Not reliable"
        media_part = (
            f" Meanwhile, Google News headlines show a net sentiment of {news_net:+.2f}."
            if isinstance(news_net, (int, float))
            else ""
        )
        statement = (
            f"Final Decision: Public sentiment cannot be reliably determined because {uncertain_count} of {len(yt)} "
            f"YouTube comments were uncertain (>40%). Based on the remaining {usable_count} usable comments, "
            f"YouTube net sentiment is {yt_net:+.2f}.{media_part}"
        )
    elif usable_count < MIN_USABLE_COMMENTS or yt_net is None:
        verdict = "Not enough data"
        statement = (
            f"Final Decision: Insufficient data to make a reliable call—only {usable_count} usable YouTube comments "
            f"were found (minimum {MIN_USABLE_COMMENTS} required)."
        )
    else:
        if yt_net >= VERDICT_FAVOURABLE_THRESHOLD:
            verdict = "Mostly favourable"
            tone = "mostly favourable"
        elif yt_net <= VERDICT_UNFAVOURABLE_THRESHOLD:
            verdict = "Mostly unfavourable"
            tone = "mostly unfavourable"
        else:
            verdict = "Mixed"
            tone = "mixed"

        if isinstance(news_net, (int, float)) and isinstance(gap_score, (int, float)):
            if abs(gap_score) < 5:
                gap_text = f"closely aligned with Google News media sentiment ({news_net:+.2f}, gap {gap_score:+.2f})"
            elif gap_score > 0:
                if yt_net < 0 and news_net < 0:
                    gap_text = f"less negative than Google News media sentiment ({news_net:+.2f}, gap {gap_score:+.2f})"
                else:
                    gap_text = f"more positive than Google News media sentiment ({news_net:+.2f}, gap {gap_score:+.2f})"
            else:
                if yt_net > 0 and news_net > 0:
                    gap_text = f"less positive than Google News media sentiment ({news_net:+.2f}, gap {gap_score:+.2f})"
                else:
                    gap_text = f"more negative than Google News media sentiment ({news_net:+.2f}, gap {gap_score:+.2f})"
        else:
            gap_text = "with insufficient Google News data to measure the media gap"

        statement = (
            f"Final Decision: Public sentiment on YouTube is {tone} (net {yt_net:+.2f} across {usable_count} usable comments), "
            f"and is {gap_text}."
        )

    examples = [
        {
            "text": r.get("text", ""),
            "sentiment": r.get("sentiment", ""),
            "created_at": r.get("created_at", ""),
        }
        for r in usable[:3]
    ]

    return {
        "verdict": verdict,
        "decision_statement": statement,
        "youtube_net_sentiment": yt_net,
        "usable_sample_size": usable_count,
        "uncertain_count": uncertain_count,
        "gap_with_news": (gap_info or {}).get("gap_score", "not enough data"),
        "example_comments": examples,
        "disclaimer": "This verdict reflects only the collected data.",
    }


def compute_public_vs_media_gap(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute net sentiment per source and Gap score = YouTube net - News net."""
    yt = [r for r in results if (r.get("platform") or "").lower() == "youtube" or (r.get("source_type") or "").lower() == "public"]
    news = [r for r in results if (r.get("platform") or "").lower() == "google_news" or (r.get("source_type") or "").lower() == "media"]

    yt_net = compute_net_sentiment(yt)
    news_net = compute_net_sentiment(news)

    if len(yt) < 30 or len(news) < 30 or yt_net is None or news_net is None:
        gap_score = "not enough data"
    else:
        gap_score = round(yt_net - news_net, 2)

    return {
        "youtube_count": len(yt),
        "news_count": len(news),
        "youtube_net_sentiment": yt_net,
        "news_net_sentiment": news_net,
        "gap_score": gap_score,
    }


def compute_daily_timeline(results: List[Dict[str, Any]], min_items_per_day: int = 20, shift_threshold: float = 25.0) -> List[Dict[str, Any]]:
    """Group by day, flag days with 25+ point net sentiment shift (min 20 items/day), and attach headlines."""
    by_day: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in results:
        day = _parse_date(item.get("created_at") or item.get("timestamp"))
        if day:
            by_day[day].append(item)

    timeline: List[Dict[str, Any]] = []
    prev_net: Optional[float] = None
    prev_count: int = 0

    for day in sorted(by_day.keys()):
        day_items = by_day[day]
        count = len(day_items)
        if count < min_items_per_day:
            continue
        net = compute_net_sentiment(day_items)
        flagged = False
        shift = None

        if prev_net is not None and net is not None and count >= min_items_per_day and prev_count >= min_items_per_day:
            shift = round(net - prev_net, 2)
            if abs(shift) >= shift_threshold:
                flagged = True

        headlines = [
            x.get("text", "")
            for x in day_items
            if (x.get("platform") or "").lower() == "google_news" or (x.get("source_type") or "").lower() == "media"
        ]

        entry: Dict[str, Any] = {
            "date": day,
            "count": count,
            "net_sentiment": net,
            "flagged": flagged,
            "shift": shift,
        }
        if flagged:
            entry["headlines"] = headlines

        timeline.append(entry)
        prev_net = net
        prev_count = count

    return timeline


def extract_keywords_by_source(results: List[Dict[str, Any]], top_n: int = 10) -> Dict[str, List[Dict[str, Any]]]:
    """Extract top keywords separately for YouTube and Google News."""
    def _top_words(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        counts: Counter = Counter()
        for item in items:
            words = re.findall(r"[\u0900-\u097Fa-zA-Z]{3,}", (item.get("text") or "").lower())
            for w in words:
                if w not in STOPWORDS:
                    counts[w] += 1
        return [{"keyword": k, "count": v} for k, v in counts.most_common(top_n)]

    yt = [r for r in results if (r.get("platform") or "").lower() == "youtube" or (r.get("source_type") or "").lower() == "public"]
    news = [r for r in results if (r.get("platform") or "").lower() == "google_news" or (r.get("source_type") or "").lower() == "media"]
    return {
        "youtube": _top_words(yt),
        "google_news": _top_words(news),
    }


_EMBEDDER = None


def _get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _EMBEDDER


GENERIC_REPLIES = {
    "correct sir", "right sir", "nice video", "good video", "super", "nice",
    "fake", "true", "false", "ok", "okay", "yes", "no", "agreed", "agree",
}


def filter_relevant_comments(
    items: List[Dict[str, Any]],
    topic: str,
    threshold: float = 0.25,
    borderline_low: float = 0.18,
) -> tuple:
    """Score YouTube comments against EN/HI/MR topic sentences; exclude off-topic and mark generic replies."""
    yt = [x for x in items if (x.get("platform") or "").lower() == "youtube"]
    others = [x for x in items if (x.get("platform") or "").lower() != "youtube"]
    if not yt:
        return items, {"kept": 0, "off_topic_removed": 0, "borderline_count": 0, "generic_count": 0, "rejected_samples": []}

    model = _get_embedder()
    topic_sentences = [
        topic,
        f"Public opinion on {topic} in India",
        f"{topic} पर जनता की राय",
        f"{topic} बद्दल लोकांचे मत",
    ]
    topic_embs = model.encode(topic_sentences, normalize_embeddings=True)
    texts = [x.get("text", "") for x in yt]
    embs = model.encode(texts, normalize_embeddings=True)

    kept = []
    rejected = []
    borderline_count = 0
    generic_count = 0

    for item, emb in zip(yt, embs):
        score = float(max((t_emb * emb).sum() for t_emb in topic_embs))
        item["relevance_score"] = round(score, 4)
        lower_text = re.sub(r"[^\w\s]", "", (item.get("text") or "").lower()).strip()
        word_count = len(lower_text.split())

        if lower_text in GENERIC_REPLIES:
            item["sentiment"] = "no clear opinion"
            generic_count += 1
            kept.append(item)
        elif score >= threshold:
            kept.append(item)
        elif score >= borderline_low and word_count < 6:
            borderline_count += 1
            item["borderline_relevance"] = True
            kept.append(item)
        else:
            rejected.append(item)

    stats = {
        "kept": len(kept),
        "off_topic_removed": len(rejected),
        "borderline_count": borderline_count,
        "generic_count": generic_count,
        "rejected_samples": rejected[:20],
    }
    return kept + others, stats


def build_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Single summary function used by verdict, gap score, charts, timeline, and export."""
    gap = compute_public_vs_media_gap(results)
    verdict = compute_decision_verdict(results, gap)
    timeline = compute_daily_timeline(results)
    keywords = extract_keywords_by_source(results)
    return {
        "total_posts": len(results),
        "sentiment_gap": gap,
        "decision_panel": verdict,
        "daily_timeline": timeline,
        "keywords_by_source": keywords,
    }
