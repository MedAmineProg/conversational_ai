"""In-domain intent tier: frozen sentence-transformer embeddings + a trained
logistic-regression head (see evaluation/train_intent_model.py).

Loads the artifact produced by the trainer under models/finetuned_intent/.
Raises on init if the model or its dependencies are missing, so the classifier
manager marks this tier unavailable and degrades gracefully — exactly like the
ALBERT tier when transformers isn't installed.
"""

import json
import logging
import os
import time
from typing import Any, Dict, Optional, Tuple

from server.paths import REPO_ROOT

logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(REPO_ROOT, "models", "finetuned_intent")


class EmbeddingIntentClassifier:
    """Sentence-embedding + logistic-regression intent classifier."""

    def __init__(self):
        classifier_path = os.path.join(MODEL_DIR, "classifier.joblib")
        meta_path = os.path.join(MODEL_DIR, "meta.json")
        if not os.path.exists(classifier_path) or not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"No fine-tuned model at {MODEL_DIR}. Train it with "
                "`python -m evaluation.train_intent_model`."
            )

        import joblib
        from sentence_transformers import SentenceTransformer

        with open(meta_path, encoding="utf-8") as f:
            self.meta = json.load(f)
        self.head = joblib.load(classifier_path)
        logger.info(f"Loading sentence-transformer {self.meta['st_model_name']}...")
        self.encoder = SentenceTransformer(self.meta["st_model_name"])
        logger.info("Fine-tuned embedding intent classifier ready")

    def classify_intent(self, text: str) -> Dict[str, Any]:
        start = time.time()
        emb = self.encoder.encode([text], normalize_embeddings=True)
        proba = self.head.predict_proba(emb)[0]
        best = int(proba.argmax())
        intent = str(self.head.classes_[best])
        confidence = float(proba[best])
        return {
            "intent": intent,
            "confidence": confidence,
            "entities": {},
            "method": "finetuned_embedding",
            "inference_time_ms": (time.time() - start) * 1000,
        }

    def classify_intent_and_extract_entities(
        self, text: str, previous_intent: Optional[str] = None
    ) -> Tuple[str, Dict[str, Any], float]:
        result = self.classify_intent(text)
        return result["intent"], result["entities"], result["confidence"]
