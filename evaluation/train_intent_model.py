"""Train an in-domain intent classifier: frozen sentence-transformer embeddings
+ a logistic-regression head, on the project's own 23-intent gold set.

    python -m evaluation.train_intent_model

Produces a reusable model under models/finetuned_intent/ (gitignored) and an
honest, leakage-free evaluation: the head is scored on a held-out test split,
and the rule/ALBERT baselines are scored on that SAME split for a fair
comparison. A 5-fold CV estimate is also reported (the gold set is small).
"""

import json
import logging
import os
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from evaluation import data, metrics

logging.basicConfig(level=logging.WARNING)

ST_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_DIR = os.path.join("models", "finetuned_intent")
REPORT_PATH = os.path.join("evaluation", "results", "finetuned_report.md")
RANDOM_STATE = 42


def _encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(ST_MODEL_NAME)


def _make_head():
    return LogisticRegression(class_weight="balanced", max_iter=2000, C=10.0)


def _equiv_acc(preds, golds):
    return metrics.score_tier(list(preds), list(golds))["equiv_accuracy"]


def main():
    rows = data.load_indomain()
    texts = [r["text"] for r in rows]
    labels = [r["intent"] for r in rows]
    print(f"Loaded {len(texts)} utterances across {len(set(labels))} intents")

    print(f"Encoding with {ST_MODEL_NAME} (downloads on first run)...")
    enc = _encoder()
    X = np.asarray(enc.encode(texts, show_progress_bar=False, normalize_embeddings=True))
    y = np.asarray(labels)

    # --- 5-fold stratified CV (robust estimate on a small set) ---
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = []
    for tr, te in skf.split(X, y):
        head = _make_head().fit(X[tr], y[tr])
        cv_scores.append(_equiv_acc(head.predict(X[te]), y[te]))
    cv_mean, cv_std = float(np.mean(cv_scores)), float(np.std(cv_scores))
    print(f"5-fold CV equiv-accuracy: {cv_mean:.3f} +/- {cv_std:.3f}")

    # --- single held-out split for a leakage-free baseline comparison ---
    idx = np.arange(len(texts))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    head = _make_head().fit(X[tr_idx], y[tr_idx])
    test_texts = [texts[i] for i in te_idx]
    test_golds = [labels[i] for i in te_idx]

    ft_preds = head.predict(X[te_idx])
    ft_metrics = metrics.score_tier(list(ft_preds), test_golds)

    # Baselines on the SAME held-out test utterances (they don't train, so no leakage).
    from server.nlu.rule_based_classifier import ImprovedRuleBasedClassifier
    rule = ImprovedRuleBasedClassifier()
    rule_preds = [rule.classify_intent(t)["intent"] for t in test_texts]
    rule_metrics = metrics.score_tier(rule_preds, test_golds)

    albert_metrics = None
    try:
        from server.nlu.albert_enhanced_classifier import AlbertEnhancedClassifier
        albert = AlbertEnhancedClassifier()
        albert_preds = [albert.classify_intent_and_extract_entities(t)[0] for t in test_texts]
        albert_metrics = metrics.score_tier(albert_preds, test_golds)
    except Exception as e:
        print(f"(skipping ALBERT baseline: {e})")

    # --- persist the model + metadata ---
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(head, os.path.join(MODEL_DIR, "classifier.joblib"))
    meta = {
        "st_model_name": ST_MODEL_NAME,
        "labels": sorted(set(labels)),
        "n_total": len(texts),
        "n_train_holdout": int(len(tr_idx)),
        "cv_equiv_accuracy_mean": round(cv_mean, 4),
        "cv_equiv_accuracy_std": round(cv_std, 4),
        "holdout_equiv_accuracy": ft_metrics["equiv_accuracy"],
        "trained_unix": int(time.time()),
    }
    with open(os.path.join(MODEL_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Retrain on ALL data for the shipped model (after honest eval is recorded).
    final_head = _make_head().fit(X, y)
    joblib.dump(final_head, os.path.join(MODEL_DIR, "classifier.joblib"))
    print(f"Saved model to {MODEL_DIR}/ (trained on all {len(texts)} examples)")

    _write_report(ft_metrics, rule_metrics, albert_metrics, cv_mean, cv_std, len(te_idx))
    print(f"\nWrote {REPORT_PATH}")
    print("\n=== Held-out test comparison (equiv accuracy) ===")
    print(f"  rule       {rule_metrics['equiv_accuracy']:.3f}")
    if albert_metrics:
        print(f"  albert     {albert_metrics['equiv_accuracy']:.3f}")
    print(f"  finetuned  {ft_metrics['equiv_accuracy']:.3f}   (CV {cv_mean:.3f} +/- {cv_std:.3f})")


def _row(name, m):
    return (f"| {name} | {m['n']} | {m['strict_accuracy']} | **{m['equiv_accuracy']}** | "
            f"{m['macro_f1']} |")


def _write_report(ft, rule, albert, cv_mean, cv_std, n_test):
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    lines = [
        "# Fine-tuned Intent Model — Evaluation\n",
        f"_Generated by `python -m evaluation.train_intent_model`. Encoder: `{ST_MODEL_NAME}`, "
        "head: logistic regression._\n",
        "## Held-out test split (leakage-free)\n",
        f"Trained on 80% of the gold set, evaluated on the held-out {n_test}-example test split. "
        "Baselines are scored on the **same** held-out utterances (they don't train, so this is a "
        "fair comparison). Equiv accuracy is the headline (equivalence-aware).\n",
        "| Tier | N | Strict acc | Equiv acc | Macro-F1 |",
        "|---|---|---|---|---|",
        _row("rule", rule),
    ]
    if albert:
        lines.append(_row("albert", albert))
    lines.append(_row("finetuned (this model)", ft))
    lines += [
        "",
        f"**5-fold cross-validation** equiv-accuracy: **{cv_mean:.3f} ± {cv_std:.3f}** "
        "(more robust than the single split given the small set).\n",
        "### Per-intent — finetuned model (held-out)\n",
        "| Intent | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for intent, s in sorted(ft["per_intent"].items()):
        lines.append(f"| {intent} | {s['precision']} | {s['recall']} | {s['f1']} | {s['support']} |")
    lines += [
        "",
        "## Notes\n",
        "- The shipped model (`models/finetuned_intent/`, gitignored) is retrained on all 559 "
        "examples after this eval is recorded; the numbers above reflect held-out / CV performance.",
        "- Same gold-set caveat as the main report: hand-authored, indicative not gold-standard; "
        "rare intents have low support so per-intent numbers on those are noisy.",
        "- Reproduce: `python -m evaluation.train_intent_model`.",
    ]
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
