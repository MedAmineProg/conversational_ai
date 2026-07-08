"""CLINC150 -> Call Assistant canonical-intent mapping (deliberately conservative).

CLINC150 is a 150-intent personal-assistant benchmark; most of its intents
(banking, auto, kitchen, smart-home, meta/small-talk) have no honest equivalent
in a business-reception taxonomy, and several are false friends — e.g. CLINC
`transfer` means transferring money between bank accounts, NOT our
`transfer_request` (route the caller to a department). So we map ONLY the
intents that genuinely correspond and drop the rest (mapped to None).

CLINC's value here is therefore twofold and reported separately from the
in-domain headline:
  1. an out-of-scope (OOS) robustness check — its 1000 `oos` utterances SHOULD
     come back as unclear_request/other_request (or low confidence);
  2. a small, differently-phrased in-scope subset for the overlapping intents,
     testing whether the classifiers generalize beyond our own phrasings.
"""

import json
import os
import urllib.request
from typing import Dict, List, Optional, Tuple

_CACHE = os.path.join(os.path.dirname(__file__), "cache", "clinc150_data_full.json")
_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"

# CLINC intent -> our canonical intent. Only clearly-defensible overlaps.
CLINC_TO_CANONICAL: Dict[str, str] = {
    "greeting": "greeting",
    "goodbye": "goodbye",
    "thank_you": "thank_you",
    "yes": "confirm",
    "no": "deny",
    "schedule_meeting": "appointment",
    "meeting_schedule": "appointment",
    "restaurant_reservation": "appointment_booking",
    "confirm_reservation": "appointment",
    "cancel_reservation": "appointment",
    "accept_reservations": "information_request",
    "definition": "information_request",
    "directions": "location",
    "current_location": "location",
    "share_location": "location",
    "distance": "location",
}

# An OOS utterance is "handled correctly" if the classifier declines to commit
# to a real intent (or is low-confidence — the harness also checks confidence).
OOS_ACCEPTABLE = {"unclear_request", "other_request"}


def _ensure_cached() -> dict:
    if not os.path.exists(_CACHE):
        os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
        with urllib.request.urlopen(_URL, timeout=60) as r:
            data = json.load(r)
        with open(_CACHE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    with open(_CACHE, encoding="utf-8") as f:
        return json.load(f)


def load_inscope(splits=("test",)) -> List[Tuple[str, str]]:
    """Mapped in-scope (text, canonical_intent) pairs from the given splits."""
    data = _ensure_cached()
    rows = []
    for split in splits:
        for text, clinc_intent in data.get(split, []):
            mapped = CLINC_TO_CANONICAL.get(clinc_intent)
            if mapped:
                rows.append((text, mapped))
    return rows


def load_oos(splits=("oos_test",)) -> List[str]:
    """Out-of-scope utterances (no valid intent)."""
    data = _ensure_cached()
    return [text for split in splits for text, _ in data.get(split, [])]


def coverage_summary() -> dict:
    inscope = load_inscope()
    per: Dict[str, int] = {}
    for _, intent in inscope:
        per[intent] = per.get(intent, 0) + 1
    return {
        "clinc_intents_mapped": len(CLINC_TO_CANONICAL),
        "canonical_intents_covered": sorted(set(CLINC_TO_CANONICAL.values())),
        "inscope_examples": len(inscope),
        "per_intent": per,
        "oos_examples": len(load_oos()),
    }
