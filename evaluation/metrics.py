"""Scoring utilities — equivalence-aware, fair across classifier tiers.

Different tiers legitimately return different spellings of the same intent
(e.g. rule-based says "agent_availability", the LLM says "speak_to_agent").
To compare them fairly we collapse each intent to a *group representative*
(from server.intents.EQUIVALENCE_GROUPS) before scoring, so synonym
differences don't count as errors. We report exact-match ("strict") accuracy
too, for transparency about raw spelling agreement.
"""

from collections import Counter
from statistics import mean
from typing import Dict, List, Optional

from sklearn.metrics import precision_recall_fscore_support

from server.intents import EQUIVALENCE_GROUPS
from server.nlu.intent_mapper import IntentMapper

_mapper = IntentMapper()

# intent -> representative label of its equivalence group
_REPR: Dict[str, str] = {}
for _group in EQUIVALENCE_GROUPS:
    _rep = sorted(_group)[0]
    for _member in _group:
        _REPR[_member] = _rep


def repr_of(intent: str) -> str:
    """Collapse an intent to its equivalence-group representative."""
    return _REPR.get(_mapper.to_canonical(intent), _mapper.to_canonical(intent))


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(pct / 100.0 * (len(s) - 1)))))
    return s[k]


def score_tier(
    preds: List[str],
    golds: List[str],
    confidences: Optional[List[float]] = None,
    latencies_ms: Optional[List[float]] = None,
) -> dict:
    """Metrics for one tier's predictions against gold labels."""
    n = len(golds)
    assert len(preds) == n, "preds/golds length mismatch"

    strict = sum(p == g for p, g in zip(preds, golds))
    rep_preds = [repr_of(p) for p in preds]
    rep_golds = [repr_of(g) for g in golds]
    equiv = sum(p == g for p, g in zip(rep_preds, rep_golds))

    labels = sorted(set(rep_golds))
    p, r, f1, support = precision_recall_fscore_support(
        rep_golds, rep_preds, labels=labels, average=None, zero_division=0
    )
    per_intent = {
        lab: {"precision": round(pp, 3), "recall": round(rr, 3),
              "f1": round(ff, 3), "support": int(ss)}
        for lab, pp, rr, ff, ss in zip(labels, p, r, f1, support)
    }
    macro_f1 = float(mean(f1)) if len(f1) else 0.0

    # top confusions (equivalence-collapsed)
    confusions = Counter(
        (g, p) for g, p in zip(rep_golds, rep_preds) if g != p
    )
    top_confusions = [
        {"gold": g, "predicted": p, "count": c}
        for (g, p), c in confusions.most_common(10)
    ]

    out = {
        "n": n,
        "strict_accuracy": round(strict / n, 4) if n else 0.0,
        "equiv_accuracy": round(equiv / n, 4) if n else 0.0,
        "macro_f1": round(macro_f1, 4),
        "per_intent": per_intent,
        "top_confusions": top_confusions,
    }
    if latencies_ms:
        out["latency_ms_mean"] = round(mean(latencies_ms), 2)
        out["latency_ms_p95"] = round(_percentile(latencies_ms, 95), 2)
    if confidences:
        out["confidence_mean"] = round(mean(confidences), 3)
    return out


def derive_hybrid(
    albert: List[dict], llm: List[dict], golds: List[str], threshold: float
) -> dict:
    """Replicate _classify_hybrid's cascade offline from per-example albert &
    llm outputs, at a given confidence threshold. Each element of albert/llm is
    {"pred", "conf"}. Returns scored metrics + the fraction that reached the LLM.
    """
    preds, reached = [], 0
    for a, l, in zip(albert, llm):
        if a["conf"] >= threshold:
            preds.append(a["pred"])
            continue
        reached += 1
        # LLM adjudicates
        if _mapper.are_equivalent(_mapper.to_canonical(a["pred"]), _mapper.to_canonical(l["pred"])):
            preds.append(l["pred"])
        elif l["conf"] >= a["conf"]:
            preds.append(l["pred"])
        else:
            preds.append(a["pred"])
    result = score_tier(preds, golds)
    result["pct_reached_llm"] = round(100.0 * reached / len(golds), 1) if golds else 0.0
    result["threshold"] = threshold
    return result


def threshold_analysis(
    preds: List[str],
    golds: List[str],
    confidences: List[float],
    thresholds: List[float],
    llm_acc: float = 0.91,
) -> List[dict]:
    """For each candidate tier-2 confidence threshold, compute the hybrid
    trade-off from per-example (pred, gold, confidence):

      - coverage: fraction handled cheaply (confidence >= t, no LLM call)
      - kept_accuracy: equivalence-aware accuracy on that confident subset
      - escalation_rate: fraction sent to the LLM (cost proxy)
      - expected_hybrid_acc: kept_accuracy*coverage + llm_acc*escalation_rate
        (llm_acc is the measured LLM aggregate accuracy, an explicit assumption)
    """
    n = len(golds)
    rows = []
    for t in thresholds:
        keep = [i for i in range(n) if confidences[i] >= t]
        coverage = len(keep) / n if n else 0.0
        if keep:
            kept_acc = sum(repr_of(preds[i]) == repr_of(golds[i]) for i in keep) / len(keep)
        else:
            kept_acc = 0.0
        escalation = 1.0 - coverage
        rows.append({
            "threshold": round(float(t), 2),
            "coverage": round(coverage, 3),
            "kept_accuracy": round(kept_acc, 3),
            "escalation_rate": round(escalation, 3),
            "expected_hybrid_acc": round(kept_acc * coverage + llm_acc * escalation, 3),
        })
    return rows


def recommend_threshold(rows: List[dict], target: float = 0.90, min_coverage: float = 0.05) -> float:
    """Smallest threshold whose cheap-tier accuracy reaches `target` (~LLM
    quality): above it the cheap tier is as good as the LLM so escalating wastes
    a call; this maximizes coverage while matching quality. Falls back to the
    threshold with the best expected hybrid accuracy if none reach target."""
    qualifying = [r for r in rows if r["kept_accuracy"] >= target and r["coverage"] >= min_coverage]
    if qualifying:
        return min(qualifying, key=lambda r: r["threshold"])["threshold"]
    return max(rows, key=lambda r: r["expected_hybrid_acc"])["threshold"]


def score_oos(preds: List[str], confidences: List[float], acceptable: set,
              conf_cutoff: float = 0.5) -> dict:
    """Out-of-scope robustness: an OOS input is handled well if the tier either
    predicts an acceptable fallback intent OR is below the confidence cutoff."""
    n = len(preds)
    good = sum(
        (p in acceptable) or (c is not None and c < conf_cutoff)
        for p, c in zip(preds, confidences)
    )
    return {
        "n": n,
        "oos_handled_rate": round(good / n, 4) if n else 0.0,
        "conf_cutoff": conf_cutoff,
    }
