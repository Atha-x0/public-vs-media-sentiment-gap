import argparse
import csv
import random
from collections import defaultdict
from typing import Any, Dict, List

from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from analyzer import SentimentAnalyzer
from social_media_collector import SocialMediaCollector

load_dotenv()

LABELS = ["positive", "neutral", "negative"]


def export_sample(topic: str, output_csv: str, sample_size: int = 200, seed: int = 42) -> None:
    collector = SocialMediaCollector()
    items = collector.collect_all_platforms(topic)
    if collector.last_warnings:
        print("Warnings:", collector.last_warnings)

    if not items:
        print("No real items collected; CSV not written.")
        return

    rng = random.Random(seed)
    chosen = rng.sample(items, min(sample_size, len(items)))

    fieldnames = ["platform", "id", "text", "created_at", "url", "language", "label"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in chosen:
            writer.writerow(
                {
                    "platform": item.get("platform", ""),
                    "id": item.get("id", ""),
                    "text": item.get("text", ""),
                    "created_at": item.get("created_at", ""),
                    "url": item.get("url", ""),
                    "language": item.get("language", "unknown"),
                    "label": "",  # Intentionally empty for manual labeling
                }
            )

    print(f"Exported {len(chosen)} real items to {output_csv} with empty 'label' column.")


def _evaluate_predictions(y_true: List[str], y_pred: List[str], name: str) -> None:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print(f"Confusion Matrix (rows/cols = {LABELS}):")
    print(cm)


def compare_models(input_csv: str) -> None:
    rows: List[Dict[str, str]] = []
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lbl = (row.get("label") or "").strip().lower()
            if lbl in LABELS and (row.get("text") or "").strip():
                rows.append(row)

    if not rows:
        print(f"No labeled rows found in {input_csv}. Fill the 'label' column with positive/neutral/negative first.")
        return

    analyzer = SentimentAnalyzer()
    y_true: List[str] = [r["label"].strip().lower() for r in rows]
    vader_preds: List[str] = []
    trans_preds: List[str] = []

    # VADER predictions
    for r in rows:
        vader_preds.append(analyzer.analyze_sentiment_vader(r["text"])["sentiment"])

    # Transformer predictions (or fallback if model not loaded)
    trans_results = analyzer.analyze_bulk([{"text": r["text"]} for r in rows])
    trans_preds = [res["sentiment"] for res in trans_results]

    _evaluate_predictions(y_true, vader_preds, "VADER")
    _evaluate_predictions(y_true, trans_preds, "Transformer (XLM-RoBERTa)")

    # Breakdown by language
    by_lang: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_lang[(r.get("language") or "unknown").strip() or "unknown"].append(idx)

    print("\n=== Results by Language ===")
    for lang, idxs in sorted(by_lang.items()):
        yt_l = [y_true[i] for i in idxs]
        vp_l = [vader_preds[i] for i in idxs]
        tp_l = [trans_preds[i] for i in idxs]
        print(
            f"{lang} (n={len(idxs)}): "
            f"VADER acc={accuracy_score(yt_l, vp_l):.4f}, "
            f"Transformer acc={accuracy_score(yt_l, tp_l):.4f}"
        )

    # Wrong predictions
    print("\n=== Wrong Predictions ===")
    for i, r in enumerate(rows):
        if vader_preds[i] != y_true[i] or trans_preds[i] != y_true[i]:
            print(
                f"[{i+1}] true={y_true[i]} | vader={vader_preds[i]} | transformer={trans_preds[i]} | "
                f"text={r['text'][:100]}"
            )


def main():
    parser = argparse.ArgumentParser(description="Export real items for labeling and compare VADER vs Transformer.")
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Export up to 200 random real items with empty label column.")
    exp.add_argument("--topic", default="Cricket India", help="Topic to collect.")
    exp.add_argument("--output", default="evaluation_sample.csv", help="Output CSV path.")
    exp.add_argument("--limit", type=int, default=200, help="Max items to export.")

    cmp_p = sub.add_parser("compare", help="Compare VADER vs Transformer on labeled CSV.")
    cmp_p.add_argument("--input", default="evaluation_sample.csv", help="Labeled CSV path.")

    args = parser.parse_args()
    if args.command == "export":
        export_sample(args.topic, args.output, sample_size=args.limit)
    elif args.command == "compare":
        compare_models(args.input)


if __name__ == "__main__":
    main()
