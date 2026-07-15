"""Opt-in review-logging flywheel.

Appends each NLU prediction to a JSONL review queue so real in-domain
utterances accumulate for later human labeling and retraining. Disabled by
default (it records user speech); enabled via LOG_NLU_SAMPLES=true. Failures
here must never affect a request, so every call is best-effort.
"""

import json
import logging
import os
import time

from server.config import get_settings

logger = logging.getLogger(__name__)


def log_prediction(text: str, intent: str, confidence: float, classifier_type: str) -> None:
    """Best-effort append of one prediction to the review queue (no-op unless
    LOG_NLU_SAMPLES is set)."""
    settings = get_settings()
    if not settings.log_nlu_samples:
        return
    try:
        path = settings.nlu_sample_log_path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        row = {
            "ts": int(time.time()),
            "text": text,
            "predicted_intent": intent,
            "confidence": round(float(confidence), 4),
            "classifier_type": classifier_type,
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as e:  # never break a request over logging
        logger.warning(f"Could not log NLU sample: {e}")
