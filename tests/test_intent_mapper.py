"""Unit tests for IntentMapper — the cross-tier taxonomy reconciler."""

import pytest

from server.nlu.intent_mapper import IntentMapper


@pytest.fixture(scope="module")
def mapper():
    return IntentMapper()


def test_identical_intents_are_equivalent(mapper):
    assert mapper.are_equivalent("greeting", "greeting")


@pytest.mark.parametrize(
    "a,b",
    [
        ("speak_to_agent", "agent_availability"),
        ("agent_availability", "transfer_request"),
        ("appointment", "appointment_booking"),
        ("leave_message", "message_taking"),
        ("general_inquiry", "information_request"),
    ],
)
def test_synonym_pairs_are_equivalent(mapper, a, b):
    assert mapper.are_equivalent(a, b)
    assert mapper.are_equivalent(b, a)  # symmetric


def test_unrelated_intents_are_not_equivalent(mapper):
    assert not mapper.are_equivalent("greeting", "agent_availability")
    assert not mapper.are_equivalent("complaint", "appointment")


def test_canonical_passthrough(mapper):
    assert mapper.to_canonical("greeting") == "greeting"


@pytest.mark.parametrize(
    "orphan,expected",
    [
        ("feedback", "other_request"),
        ("billing_support", "information_request"),
        ("account_support", "information_request"),
    ],
)
def test_albert_orphan_intents_map_to_canon(mapper, orphan, expected):
    assert mapper.to_canonical(orphan) == expected


def test_unknown_intent_maps_to_unclear(mapper):
    assert mapper.to_canonical("totally_made_up") == "unclear_request"
