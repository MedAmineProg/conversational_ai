"""Tests for the fine-tuned embedding intent tier.

Skipped unless the model has been trained (models/finetuned_intent/ present) and
sentence-transformers is installed — keeps CI hermetic (it has neither).
"""

import os

import pytest

pytest.importorskip("sentence_transformers")
pytest.importorskip("joblib")

from server.nlu.embedding_classifier import MODEL_DIR, EmbeddingIntentClassifier

_HAS_MODEL = os.path.exists(os.path.join(MODEL_DIR, "classifier.joblib"))
pytestmark = pytest.mark.skipif(
    not _HAS_MODEL,
    reason="fine-tuned model not trained (run `python -m evaluation.train_intent_model`)",
)


@pytest.fixture(scope="module")
def clf():
    return EmbeddingIntentClassifier()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("how much does it cost", "pricing"),
        ("what time do you open", "ask_hours"),
        ("yes that works", "confirm"),
        ("no thanks", "deny"),
    ],
)
def test_fine_intents_recognized(clf, text, expected):
    # These are exactly the fine intents the rule/ALBERT tiers score 0 on.
    intent, entities, confidence = clf.classify_intent_and_extract_entities(text)
    assert intent == expected
    assert 0.0 < confidence <= 1.0
    assert isinstance(entities, dict)


def test_missing_model_raises(tmp_path, monkeypatch):
    # Point at an empty dir -> should raise (so the manager degrades gracefully).
    import server.nlu.embedding_classifier as mod
    monkeypatch.setattr(mod, "MODEL_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        mod.EmbeddingIntentClassifier()
