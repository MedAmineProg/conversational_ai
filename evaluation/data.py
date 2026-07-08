"""Dataset loaders for the evaluation harness."""

import json
import os
from collections import defaultdict
from typing import List, Optional, Tuple

_HERE = os.path.dirname(__file__)
_GOLD = os.path.join(_HERE, "datasets", "call_assistant_intents.jsonl")


def load_indomain(include_edge_cases: bool = True) -> List[dict]:
    """Load the in-domain gold set as a list of {text, intent, source, category?}."""
    rows = []
    with open(_GOLD, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not include_edge_cases and row.get("source") == "edge_case":
                continue
            rows.append(row)
    return rows


def stratified_sample(rows: List[dict], per_intent: Optional[int]) -> List[dict]:
    """Take up to `per_intent` rows for each intent (deterministic — first N).
    `per_intent=None` returns everything."""
    if per_intent is None:
        return list(rows)
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["intent"]].append(r)
    out = []
    for intent in sorted(buckets):
        out.extend(buckets[intent][:per_intent])
    return out


def texts_and_golds(rows: List[dict]) -> Tuple[List[str], List[str]]:
    return [r["text"] for r in rows], [r["intent"] for r in rows]


def load_clinc_inscope() -> List[Tuple[str, str]]:
    from evaluation.datasets.clinc150_mapping import load_inscope
    return load_inscope()


def load_clinc_oos() -> List[str]:
    from evaluation.datasets.clinc150_mapping import load_oos
    return load_oos()
