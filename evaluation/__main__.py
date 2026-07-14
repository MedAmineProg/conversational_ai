"""Intent-classification evaluation harness.

Runs the real classifier tiers over a hand-curated in-domain gold set (and,
optionally, the CLINC150 external check), producing honest, reproducible
accuracy numbers and a hybrid-threshold sweep.

    python -m evaluation                                  # offline tiers, full in-domain set
    python -m evaluation --tiers rule,albert,legacy,llm --per-intent 8 --clinc --threshold-sweep

Requires an LLM key in src/server/.env for the `llm`/hybrid tiers.
"""

import argparse
import asyncio
import sys
import time

# Windows consoles default to cp1252, which can't encode emoji that some modules
# log; force UTF-8 so nothing crashes on output.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

# Load env from repo root and from src/server/.env (where .env.example lives).
load_dotenv()
load_dotenv("src/server/.env")

from evaluation import data, metrics, report
from evaluation.datasets.clinc150_mapping import OOS_ACCEPTABLE, coverage_summary


async def _run_manager_tier(classifier_type, texts):
    from server.nlu.classifier_config import ClassifierType, IntentClassifierManager
    mgr = IntentClassifierManager(ClassifierType(classifier_type))
    out = []
    for t in texts:
        start = time.perf_counter()
        intent, _entities, conf = await mgr.classify_intent_and_extract_entities(t)
        out.append({"pred": intent, "conf": float(conf),
                    "latency": (time.perf_counter() - start) * 1000})
    return out


def _run_rule_tier(texts):
    from server.nlu.rule_based_classifier import ImprovedRuleBasedClassifier
    clf = ImprovedRuleBasedClassifier()
    out = []
    for t in texts:
        start = time.perf_counter()
        r = clf.classify_intent(t)
        out.append({"pred": r["intent"], "conf": float(r["confidence"]),
                    "latency": (time.perf_counter() - start) * 1000})
    return out


async def run_tier(name, texts):
    print(f"  running tier '{name}' over {len(texts)} examples...")
    if name == "rule":
        return _run_rule_tier(texts)
    return await _run_manager_tier(name, texts)


def _metrics_from(raw, golds):
    return metrics.score_tier(
        [r["pred"] for r in raw], golds,
        confidences=[r["conf"] for r in raw],
        latencies_ms=[r["latency"] for r in raw],
    )


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="rule,albert,legacy")
    ap.add_argument("--per-intent", type=int, default=None,
                    help="cap examples per intent (default: all). Use a small value with --tiers ...,llm")
    ap.add_argument("--clinc", action="store_true", help="also run the CLINC150 external check")
    ap.add_argument("--clinc-limit", type=int, default=200, help="cap CLINC in-scope / OOS examples")
    ap.add_argument("--threshold-sweep", action="store_true", help="sweep the hybrid confidence threshold")
    ap.add_argument("--llm-delay", type=float, default=2.0,
                    help="seconds between LLM calls (pace under provider rate limits)")
    ap.add_argument("--out", default="evaluation/results")
    args = ap.parse_args()

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]

    if "llm" in tiers:
        # Pace LLM calls so we don't trip Groq's free-tier rate limit mid-run.
        from server.nlu.llm_intent_classifier import llm_intent_classifier
        llm_intent_classifier.rate_limit_delay = args.llm_delay
        print(f"LLM pacing: {args.llm_delay}s between calls")

    # --- in-domain ---
    rows = data.stratified_sample(data.load_indomain(), args.per_intent)
    texts, golds = data.texts_and_golds(rows)
    n_intents = len(set(golds))
    print(f"In-domain: {len(texts)} examples, {n_intents} intents. Tiers: {tiers}")

    raw = {}
    for t in tiers:
        raw[t] = await run_tier(t, texts)

    tier_metrics = {t: _metrics_from(raw[t], golds) for t in tiers}

    from server.config import get_settings
    threshold = get_settings().hybrid_confidence_threshold

    indomain = {
        "n_examples": len(texts), "n_intents": n_intents,
        "tiers": dict(tier_metrics),
    }

    # derive hybrid + sweep if we have both albert and llm outputs
    if "albert" in raw and "llm" in raw:
        a = [{"pred": r["pred"], "conf": r["conf"]} for r in raw["albert"]]
        l = [{"pred": r["pred"], "conf": r["conf"]} for r in raw["llm"]]
        hyb = metrics.derive_hybrid(a, l, golds, threshold)
        indomain["tiers"]["hybrid"] = hyb
        indomain["hybrid_note"] = (
            f"`hybrid` is the rule→ALBERT→LLM cascade at threshold {threshold}, "
            f"derived from the albert+llm per-example outputs.")
        if args.threshold_sweep:
            sweep = [metrics.derive_hybrid(a, l, golds, th)
                     for th in [round(x, 2) for x in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]]]
            indomain["threshold_sweep"] = [
                {"threshold": s["threshold"], "equiv_accuracy": s["equiv_accuracy"],
                 "pct_reached_llm": s["pct_reached_llm"]} for s in sweep
            ]

    indomain["best_tier"] = max(indomain["tiers"], key=lambda k: indomain["tiers"][k]["equiv_accuracy"])

    results = {
        "config": {"tiers": tiers, "per_intent": args.per_intent,
                   "hybrid_threshold": threshold, "clinc": args.clinc},
        "indomain": indomain,
        "methodology": [
            "In-domain gold set is hand-authored (392 utterances lifted from the project's "
            "benchmark_intents seed + ~156 newly hand-written for the remaining canonical "
            "intents + 11 edge cases). It is indicative, not an independent gold standard.",
            "Equivalence-aware accuracy collapses synonymous intents to a group representative "
            "(server.intents.EQUIVALENCE_GROUPS) so tiers using different spellings compare fairly.",
            "The `hybrid` row is derived offline from the albert+llm per-example outputs using "
            "the exact _classify_hybrid cascade logic, so the threshold sweep is self-consistent.",
            "Reproducible: `python -m evaluation` regenerates results/ from committed data.",
        ],
    }

    # --- CLINC external check ---
    if args.clinc:
        print("CLINC150 external check...")
        cov = coverage_summary()
        inscope_pairs = data.load_clinc_inscope()[: args.clinc_limit]
        oos_texts = data.load_clinc_oos()[: args.clinc_limit]
        clinc_tiers = [t for t in tiers if t in ("albert", "llm", "rule")] or ["albert"]

        clinc = {"coverage": cov, "inscope": {}, "oos": {}}
        ctexts = [t for t, _ in inscope_pairs]
        cgolds = [g for _, g in inscope_pairs]
        for t in clinc_tiers:
            r = await run_tier(t, ctexts)
            clinc["inscope"][t] = _metrics_from(r, cgolds)
        for t in clinc_tiers:
            r = await run_tier(t, oos_texts)
            clinc["oos"][t] = metrics.score_oos(
                [x["pred"] for x in r], [x["conf"] for x in r], OOS_ACCEPTABLE)
        results["clinc"] = clinc

    path = report.write_report(results, args.out)
    print(f"\nWrote {path}")
    print("\n=== In-domain headline (equiv accuracy) ===")
    for name, m in indomain["tiers"].items():
        extra = f", {m['pct_reached_llm']}% LLM" if "pct_reached_llm" in m else ""
        print(f"  {name:10} equiv={m['equiv_accuracy']:.3f}  strict={m['strict_accuracy']:.3f}  macroF1={m['macro_f1']:.3f}{extra}")


if __name__ == "__main__":
    asyncio.run(main())
