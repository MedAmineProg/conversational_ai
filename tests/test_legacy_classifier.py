"""Unit tests for the legacy keyword classifier (the cascade's last-resort fallback).

Only the intent classification is asserted here. The legacy name-extraction is
known to be unreliable (e.g. it mis-parses "...message for John Doe") and is not
locked in by these tests; the hybrid path does not depend on it.
"""

from server.nlu.intent_classifier import (
    classify_intent_and_extract_entities,
    INTENT_LEAVE_MESSAGE,
    INTENT_ASK_HOURS,
)


def test_classify_leave_message():
    intent, _entities, confidence = classify_intent_and_extract_entities(
        "I want to leave a message for the manager"
    )
    assert intent == INTENT_LEAVE_MESSAGE
    assert confidence == 1.0


def test_classify_ask_hours():
    intent, entities, confidence = classify_intent_and_extract_entities(
        "What are your opening times?"
    )
    assert intent == INTENT_ASK_HOURS
    assert not entities
    assert confidence == 1.0
