import logging
import re
from typing import Any, Dict, List

from transformers import pipeline

logger = logging.getLogger(__name__)

STANCE_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
DEFAULT_CLAIM = "EVMs are trustworthy."

GENERIC_OR_SLOGAN = {
    "correct sir", "right sir", "bilkul sahi", "sahi kaha", "sahi kaha aapne",
    "nice video", "nice vid", "good video", "good vid", "great video", "great vid",
    "awesome video", "awesome vid", "best video", "best vid", "super video",
    "love this video", "amazing video", "cool video", "nice explanation",
    "great explanation", "well explained", "thanks for this video", "thanks for the video",
    "super", "nice", "fake", "true", "false",
    "jai shree ram", "jay shree ram", "har har mahadev", "bharat mata ki jai",
    "vande mataram", "jai hind", "jai bharat", "jai meena",
}

_VIDEO_PRAISE_RE = re.compile(
    r"^\s*(?:really\s+|very\s+|so\s+)?(?:nice|good|great|awesome|amazing|best|super|informative|helpful)\s+(?:vid|video|content|explanation|info|work|editing|channel)(?:\s+(?:bro|bhai|sir|ji|maam|boss|man))?\s*$",
    re.IGNORECASE,
)


def is_unclear_before_model(text: str) -> bool:
    """Mark emoji-only, slogans, video praise, and generic agreement as UNCLEAR before running the model."""
    s = (text or "").strip()
    if not s:
        return True
    # Emoji-only / no letters (Latin or Indic scripts)
    if not re.search(r"[a-zA-Z\u0900-\u097F\u0C00-\u0C7F\u0B80-\u0BFF\u0980-\u09FF]", s):
        return True
    norm = re.sub(r"[^\w\s]", "", s.lower()).strip()
    if norm in GENERIC_OR_SLOGAN:
        return True
    if _VIDEO_PRAISE_RE.match(norm):
        return True
    return False


class StanceDetector:
    """Multilingual zero-shot stance detector returning SUPPORTS, OPPOSES, or UNCLEAR."""

    def __init__(self):
        self.classifier = pipeline("zero-shot-classification", model=STANCE_MODEL)

    def predict_batch(
        self, items: List[Dict[str, Any]], claim: str = DEFAULT_CLAIM, batch_size: int = 16, min_conf: float = 0.45
    ) -> List[Dict[str, Any]]:
        if not items:
            return []

        sup_label = f"Supports the claim: {claim}"
        opp_label = f"Opposes the claim: {claim}"
        unc_label = f"Unclear or neutral about: {claim}"
        labels = [sup_label, opp_label, unc_label]

        texts_to_run = []
        run_indices = []
        results = [None] * len(items)

        for idx, item in enumerate(items):
            txt = str(item.get("text", ""))[:256]
            if is_unclear_before_model(txt):
                enriched = dict(item)
                enriched["stance"] = "UNCLEAR"
                enriched["stance_confidence"] = 1.0
                enriched["stance_model"] = "pre_filter_unclear"
                results[idx] = enriched
            else:
                texts_to_run.append(txt)
                run_indices.append(idx)

        if texts_to_run:
            outputs = self.classifier(texts_to_run, candidate_labels=labels, batch_size=batch_size, multi_label=False)
            if isinstance(outputs, dict):
                outputs = [outputs]

            for idx, out in zip(run_indices, outputs):
                top_label = out["labels"][0]
                top_score = float(out["scores"][0])
                if top_score < min_conf or top_label == unc_label:
                    stance = "UNCLEAR"
                elif top_label == sup_label:
                    stance = "SUPPORTS"
                else:
                    stance = "OPPOSES"

                enriched = dict(items[idx])
                enriched["stance"] = stance
                enriched["stance_confidence"] = round(top_score, 4)
                enriched["stance_model"] = STANCE_MODEL
                results[idx] = enriched

        return results


def extract_side_themes(
    items: List[Dict[str, Any]],
    side: str,
    max_themes: int = 3,
    examples_per_theme: int = 2,
    min_comments: int = 2,
    exclude_words: set = None,
) -> Dict[str, Any]:
    """Extract up to 3 short multi-word reason groups for a stance side with exact quoted comments.

    Never generates or rewrites comments. If multi-word grouping is not reliable,
    returns ``themes: []`` along with real ``fallback_examples`` (without theme names).
    """
    from collections import Counter
    from gap_metrics import STOPWORDS

    side_items = [
        x for x in items
        if (x.get("platform") or "").lower() == "youtube"
        and (x.get("stance") or "").upper() == side.upper()
        and (x.get("text") or "").strip()
    ]
    if len(side_items) < min_comments:
        return {
            "themes": [],
            "fallback_examples": [x["text"] for x in side_items[:examples_per_theme]],
            "message": f"Too little data for {side.upper()} reason groups ({len(side_items)} comment(s)).",
        }

    excluded = set(STOPWORDS)
    if exclude_words:
        excluded.update(w.lower() for w in exclude_words)

    tokenized_phrases = []
    phrase_freq: Counter = Counter()
    for item in side_items:
        tokens = [
            w for w in re.findall(r"[\u0900-\u097Fa-zA-Z]{2,}", item["text"].lower())
            if w not in excluded
        ]
        # Build short multi-word phrases (2-3 word n-grams) for readable reason groups.
        phrases = set()
        for n in (2, 3):
            for i in range(len(tokens) - n + 1):
                phrases.add(" ".join(tokens[i : i + n]))
        tokenized_phrases.append((item, phrases))
        for p in phrases:
            phrase_freq[p] += 1

    recurring = [(phrase, cnt) for phrase, cnt in phrase_freq.most_common() if cnt >= 2]
    # Prefer longer (3-word) phrases over overlapping 2-word sub-phrases.
    recurring.sort(key=lambda x: (x[1], len(x[0].split())), reverse=True)

    themes = []
    used_comment_ids = set()
    chosen_phrases = []
    for phrase, _ in recurring:
        if len(themes) >= max_themes:
            break
        # Skip sub-phrase already covered by a chosen phrase.
        if any(phrase in cp or cp in phrase for cp in chosen_phrases):
            continue
        matching = [item for item, pset in tokenized_phrases if phrase in pset]
        if len(matching) < 2:
            continue
        quotes = []
        for m in matching:
            mid = m.get("id") or m.get("comment_id") or m["text"]
            if mid in used_comment_ids:
                continue
            quotes.append(m["text"])
            used_comment_ids.add(mid)
            if len(quotes) >= examples_per_theme:
                break
        if not quotes:
            continue
        chosen_phrases.append(phrase)
        themes.append(
            {
                "theme": phrase,
                "comment_count": len(matching),
                "quotes": quotes,
            }
        )

    if not themes:
        return {
            "themes": [],
            "fallback_examples": [x["text"] for x in side_items[:examples_per_theme]],
            "message": f"Grouping not reliable for {side.upper()}; showing real example comments without theme names.",
        }

    return {"themes": themes, "fallback_examples": [], "message": ""}


def compute_stance_verdict(
    items: List[Dict[str, Any]],
    claim: str = DEFAULT_CLAIM,
    validated: bool = False,
    validation_status: str = None,
) -> Dict[str, Any]:
    """Compute stance verdict from SUPPORTS/OPPOSES/UNCLEAR labels."""
    yt = [x for x in items if (x.get("platform") or "").lower() == "youtube"]
    news = [x for x in items if (x.get("platform") or "").lower() == "google_news"]

    sup = [x for x in yt if x.get("stance") == "SUPPORTS"]
    opp = [x for x in yt if x.get("stance") == "OPPOSES"]
    unc = [x for x in yt if x.get("stance") == "UNCLEAR"]

    clear_total = len(sup) + len(opp)
    sup_pct = round((len(sup) / clear_total) * 100, 1) if clear_total else 0.0
    opp_pct = round((len(opp) / clear_total) * 100, 1) if clear_total else 0.0

    if clear_total < 100:
        verdict = "No side determined"
    elif sup_pct >= 60.0:
        verdict = "Most clear comments support the claim"
    elif opp_pct >= 60.0:
        verdict = "Most clear comments oppose the claim"
    else:
        verdict = "Divided"

    return {
        "claim": claim,
        "verdict": verdict,
        "validation_status": validation_status if validation_status is not None else ("validated" if validated else "unvalidated"),
        "supports_count": len(sup),
        "supports_pct": sup_pct,
        "opposes_count": len(opp),
        "opposes_pct": opp_pct,
        "unclear_count": len(unc),
        "supports_examples": [{"text": x.get("text", ""), "confidence": x.get("stance_confidence")} for x in sup[:3]],
        "opposes_examples": [{"text": x.get("text", ""), "confidence": x.get("stance_confidence")} for x in opp[:3]],
        "supports_themes": extract_side_themes(items, "SUPPORTS"),
        "opposes_themes": extract_side_themes(items, "OPPOSES"),
        "news_coverage": {
            "total": len(news),
            "supports": sum(1 for x in news if x.get("stance") == "SUPPORTS"),
            "opposes": sum(1 for x in news if x.get("stance") == "OPPOSES"),
            "unclear": sum(1 for x in news if x.get("stance") == "UNCLEAR"),
        },
    }
