"""Unit tests for the evaluation harness (metrics + data loaders). No models."""

from evaluation import data, metrics


def test_repr_collapses_equivalence_groups():
    # synonymous intents share a group representative
    assert metrics.repr_of("speak_to_agent") == metrics.repr_of("agent_availability")
    assert metrics.repr_of("appointment") == metrics.repr_of("appointment_booking")
    # unrelated intents don't
    assert metrics.repr_of("greeting") != metrics.repr_of("complaint")


def test_score_tier_perfect():
    preds = ["greeting", "complaint", "emergency"]
    golds = ["greeting", "complaint", "emergency"]
    m = metrics.score_tier(preds, golds)
    assert m["strict_accuracy"] == 1.0
    assert m["equiv_accuracy"] == 1.0
    assert m["macro_f1"] == 1.0


def test_equiv_accuracy_credits_synonyms_strict_does_not():
    preds = ["agent_availability", "appointment_booking"]
    golds = ["speak_to_agent", "appointment"]
    m = metrics.score_tier(preds, golds)
    assert m["equiv_accuracy"] == 1.0     # synonyms count as correct
    assert m["strict_accuracy"] == 0.0    # exact strings differ


def test_derive_hybrid_threshold_controls_llm_usage():
    # ALBERT confident on #1, unsure on #2
    albert = [{"pred": "greeting", "conf": 0.95}, {"pred": "complaint", "conf": 0.40}]
    llm = [{"pred": "greeting", "conf": 0.9}, {"pred": "emergency", "conf": 0.9}]
    golds = ["greeting", "emergency"]

    low = metrics.derive_hybrid(albert, llm, golds, threshold=0.5)
    # #1 skips LLM (0.95>=0.5), #2 reaches LLM (0.40<0.5) -> 50% reached
    assert low["pct_reached_llm"] == 50.0
    assert low["equiv_accuracy"] == 1.0  # LLM fixes #2

    high = metrics.derive_hybrid(albert, llm, golds, threshold=0.99)
    assert high["pct_reached_llm"] == 100.0  # both fall through


def test_score_oos():
    preds = ["unclear_request", "greeting", "other_request"]
    confs = [0.9, 0.2, 0.9]
    m = metrics.score_oos(preds, confs, acceptable={"unclear_request", "other_request"}, conf_cutoff=0.5)
    # #1 acceptable, #2 low-confidence, #3 acceptable -> all 3 handled
    assert m["oos_handled_rate"] == 1.0


def test_gold_dataset_loads_and_is_canonical():
    from server.intents import CANONICAL_INTENTS
    rows = data.load_indomain()
    assert len(rows) > 400
    assert all(r["intent"] in CANONICAL_INTENTS for r in rows)


def test_threshold_analysis_and_recommendation():
    # 5 high-confidence correct + 5 low-confidence wrong.
    preds = ["greeting"] * 5 + ["complaint"] * 5
    golds = ["greeting"] * 5 + ["pricing"] * 5
    confs = [0.9] * 5 + [0.4] * 5
    rows = metrics.threshold_analysis(preds, golds, confs, [0.3, 0.5, 0.95], llm_acc=0.91)
    by_t = {r["threshold"]: r for r in rows}

    # t=0.3 keeps everything -> 50% accurate; t=0.5 keeps only the confident-correct half.
    assert by_t[0.3]["coverage"] == 1.0
    assert by_t[0.3]["kept_accuracy"] == 0.5
    assert by_t[0.5]["coverage"] == 0.5
    assert by_t[0.5]["kept_accuracy"] == 1.0
    assert by_t[0.95]["coverage"] == 0.0  # nothing that confident

    # smallest threshold where kept-accuracy >= target
    assert metrics.recommend_threshold(rows, target=0.9) == 0.5


def test_threshold_analysis_credits_synonyms():
    # A synonymous spelling at high confidence must count as correct.
    rows = metrics.threshold_analysis(
        ["agent_availability"], ["speak_to_agent"], [0.9], [0.5]
    )
    assert rows[0]["kept_accuracy"] == 1.0


def test_stratified_sample_caps_per_intent():
    rows = data.load_indomain()
    sampled = data.stratified_sample(rows, per_intent=2)
    from collections import Counter
    counts = Counter(r["intent"] for r in sampled)
    assert all(c <= 2 for c in counts.values())
