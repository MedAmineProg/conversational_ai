"""Turn the raw review queue into a labeling worklist.

    python -m evaluation.review_samples

Reads the captured predictions (data/review_queue.jsonl), dedupes by utterance,
prioritizes the lowest-confidence ones (where the model is weakest and human
labels help most), and writes a prefilled worklist to
data/reviewed_template.jsonl — each row has the predicted intent and
`confirmed: false`. A human then fixes wrong intents, sets `confirmed: true`,
and saves the confirmed rows as data/reviewed.jsonl, which the trainer folds
into the training pool. Non-interactive (pure file transform) so it's testable.
"""

import argparse
import json
import os

QUEUE_PATH = "data/review_queue.jsonl"
TEMPLATE_PATH = "data/reviewed_template.jsonl"


def build_worklist(rows: list) -> list:
    """Dedupe by normalized text (keep the lowest-confidence sighting) and sort
    ascending by confidence so the most-uncertain samples are reviewed first."""
    by_text = {}
    for r in rows:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        key = text.lower()
        conf = float(r.get("confidence", 0.0))
        if key not in by_text or conf < by_text[key]["confidence"]:
            by_text[key] = {
                "text": text,
                "intent": r.get("predicted_intent", ""),  # prefilled guess
                "confidence": conf,
                "confirmed": False,
            }
    return sorted(by_text.values(), key=lambda r: r["confidence"])


def _read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=QUEUE_PATH)
    ap.add_argument("--out", default=TEMPLATE_PATH)
    args = ap.parse_args()

    if not os.path.exists(args.queue):
        print(f"No review queue at {args.queue}. Enable LOG_NLU_SAMPLES and use the app first.")
        return

    worklist = build_worklist(_read_jsonl(args.queue))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in worklist:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(worklist)} unique samples to {args.out} (lowest-confidence first).")
    print("Next: fix wrong `intent` values, set `confirmed: true`, and save the confirmed")
    print("rows as data/reviewed.jsonl. Then retrain: python -m evaluation.train_intent_model")


if __name__ == "__main__":
    main()
