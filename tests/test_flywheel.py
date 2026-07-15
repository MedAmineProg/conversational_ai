"""Tests for the review-logging flywheel (opt-in sample logging + review worklist)."""

import json

from server.config import get_settings


def _reset_settings():
    get_settings.cache_clear()


def test_logging_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("NLU_SAMPLE_LOG_PATH", str(tmp_path / "q.jsonl"))
    monkeypatch.delenv("LOG_NLU_SAMPLES", raising=False)
    _reset_settings()
    from server.services import sample_logger
    sample_logger.log_prediction("hello", "greeting", 0.9, "hybrid")
    assert not (tmp_path / "q.jsonl").exists()
    _reset_settings()


def test_logging_writes_row_when_enabled(tmp_path, monkeypatch):
    path = tmp_path / "q.jsonl"
    monkeypatch.setenv("LOG_NLU_SAMPLES", "true")
    monkeypatch.setenv("NLU_SAMPLE_LOG_PATH", str(path))
    _reset_settings()
    from server.services import sample_logger
    sample_logger.log_prediction("how much does it cost", "pricing", 0.83, "hybrid")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    assert rows[0]["text"] == "how much does it cost"
    assert rows[0]["predicted_intent"] == "pricing"
    assert rows[0]["confidence"] == 0.83
    assert rows[0]["classifier_type"] == "hybrid"
    _reset_settings()


def test_review_worklist_dedupes_and_sorts_by_confidence():
    from evaluation.review_samples import build_worklist
    rows = [
        {"text": "hi", "predicted_intent": "greeting", "confidence": 0.95},
        {"text": "Hi", "predicted_intent": "greeting", "confidence": 0.60},  # dup (case) lower conf
        {"text": "whatever", "predicted_intent": "other_request", "confidence": 0.30},
    ]
    work = build_worklist(rows)
    assert len(work) == 2  # "hi"/"Hi" deduped
    assert work[0]["text"] == "whatever"  # lowest confidence first
    assert work[0]["confirmed"] is False
    hi = next(w for w in work if w["text"].lower() == "hi")
    assert hi["confidence"] == 0.60  # kept the lower-confidence sighting


def test_load_augmented(tmp_path):
    from evaluation import data
    p = tmp_path / "aug.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"text": "how much does it mean cost", "intent": "pricing", "orig_text": "how much does it cost"},
        {"text": "kind of", "intent": "greeting", "orig_text": "hi there"},
    ]), encoding="utf-8")
    rows = data.load_augmented(str(p))
    assert len(rows) == 2
    assert rows[0]["orig_text"] == "how much does it cost"


def test_load_augmented_missing_returns_empty(tmp_path):
    from evaluation import data
    assert data.load_augmented(str(tmp_path / "nope.jsonl")) == []


def test_load_reviewed_filters_unconfirmed_and_noncanonical(tmp_path):
    from evaluation import data
    p = tmp_path / "reviewed.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"text": "book me in", "intent": "appointment_booking", "confirmed": True},
        {"text": "unsure one", "intent": "greeting", "confirmed": False},      # not confirmed
        {"text": "bad label", "intent": "not_a_real_intent", "confirmed": True},  # non-canonical
    ]), encoding="utf-8")
    rows = data.load_reviewed(str(p))
    assert len(rows) == 1
    assert rows[0]["intent"] == "appointment_booking"
    assert rows[0]["source"] == "reviewed"
