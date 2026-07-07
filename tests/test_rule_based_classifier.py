"""Unit tests for the rule-based fast-path classifier (tier 1 of the hybrid cascade)."""

import pytest

from server.nlu.rule_based_classifier import ImprovedRuleBasedClassifier


@pytest.fixture(scope="module")
def clf():
    return ImprovedRuleBasedClassifier()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("hello there", "greeting"),
        ("goodbye, take care", "goodbye"),
        ("I want to speak to an agent", "agent_availability"),
        ("can I book an appointment", "appointment_booking"),
        ("this is an emergency", "emergency"),
        ("I have a complaint about my order", "complaint"),
        ("my internet is broken and not working", "technical_support"),
    ],
)
def test_clear_cases_classify_correctly(clf, text, expected):
    result = clf.classify_intent(text)
    assert result["intent"] == expected


def test_confidence_is_a_probability(clf):
    result = clf.classify_intent("I want to speak to an agent")
    assert 0.0 < result["confidence"] <= 1.0


def test_unmatched_text_falls_back_to_information_request(clf):
    # No keywords match -> documented default.
    result = clf.classify_intent("xyzzy plugh frobnicate")
    assert result["intent"] == "information_request"


def test_emergency_outranks_weaker_signals(clf):
    # "emergency" has the highest pattern weight (2.0) by design.
    result = clf.classify_intent("this is an urgent emergency, I need help now")
    assert result["intent"] == "emergency"


def test_compat_tuple_interface(clf):
    intent, entities, confidence = clf.classify_intent_and_extract_entities("hello")
    assert intent == "greeting"
    assert isinstance(entities, dict)
    assert 0.0 < confidence <= 1.0
