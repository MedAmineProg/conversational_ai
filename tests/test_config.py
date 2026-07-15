"""Tests for the central Settings object."""

from server.config import Settings


def test_defaults():
    s = Settings()
    assert s.intent_classifier_type == "hybrid"
    assert s.hybrid_confidence_threshold == 0.65  # tuned from OOF calibration
    assert s.validate_twilio_signatures is False
    assert s.tts_provider == "pyttsx3"


def test_env_override(monkeypatch):
    monkeypatch.setenv("INTENT_CLASSIFIER_TYPE", "llm")
    monkeypatch.setenv("HYBRID_CONFIDENCE_THRESHOLD", "0.9")
    s = Settings()  # fresh instance reads the patched environment
    assert s.intent_classifier_type == "llm"
    assert s.hybrid_confidence_threshold == 0.9


def test_case_insensitive_env(monkeypatch):
    monkeypatch.setenv("twilio_account_sid", "AC_test")
    assert Settings().twilio_account_sid == "AC_test"
