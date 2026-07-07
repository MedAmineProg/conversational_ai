"""Hermetic integration tests for the HTTP layer.

A fresh app is built and its model-backed dependencies are overridden with
fakes, so these exercise real routing / request parsing / response shaping
WITHOUT loading Whisper, ALBERT, or TTS (and without running the lifespan).
"""

import base64

import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.dependencies import get_assistant, get_classifier, get_db_ops


class FakeAssistant:
    def __init__(self):
        self.nlu_cache_cleared = False

    async def classify(self, text, previous_intent=None):
        return ("greeting", {"sample": True}, 0.99)

    async def generate_reply(self, intent, user_text, entities=None, staff_available=None):
        return f"reply to {intent}"

    async def synthesize(self, text):
        return b"RIFFfakeaudio"

    def clear_nlu_cache(self):
        self.nlu_cache_cleared = True


class FakeClassifier:
    def __init__(self):
        self.switched_to = None
        self.caches_cleared = False

    def get_classifier_info(self):
        return {"type": "fake", "albert_available": False, "llm_available": True}

    def switch_classifier(self, new_type):
        self.switched_to = new_type

    def clear_caches(self):
        self.caches_cleared = True


class FakeDbOps:
    def __init__(self):
        self.logged = []

    def get_staff_availability(self):
        return True

    def log_call(self, **kwargs):
        self.logged.append(kwargs)


@pytest.fixture
def client():
    app = create_app()
    fake_assistant, fake_classifier, fake_db = FakeAssistant(), FakeClassifier(), FakeDbOps()
    app.dependency_overrides[get_assistant] = lambda: fake_assistant
    app.dependency_overrides[get_classifier] = lambda: fake_classifier
    app.dependency_overrides[get_db_ops] = lambda: fake_db
    # Not used as a context manager on purpose -> lifespan/model loading is skipped.
    test_client = TestClient(app)
    test_client.fakes = {"assistant": fake_assistant, "classifier": fake_classifier, "db": fake_db}
    return test_client


def test_nlu_endpoint(client):
    resp = client.post("/nlu/", json={"text": "hi there"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] == "greeting"
    assert data["text"] == "hi there"
    assert data["confidence"] == 0.99


def test_reply_endpoint_generates_and_logs(client):
    resp = client.post("/reply/", json={"intent": "greeting", "user_text": "hi"})
    assert resp.status_code == 200
    assert resp.json()["reply_text"] == "reply to greeting"
    assert client.fakes["db"].logged  # a call was logged


def test_generate_reply_endpoint(client):
    resp = client.post(
        "/generate-reply/",
        json={"intent": "complaint", "user_text": "this is broken", "staff_available": False},
    )
    assert resp.status_code == 200
    assert resp.json()["reply_text"] == "reply to complaint"


def test_tts_endpoint_returns_base64_wav(client):
    resp = client.post("/tts/", json={"text": "hello"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["text"] == "hello"
    assert base64.b64decode(data["audio"]) == b"RIFFfakeaudio"


def test_tts_rejects_empty_text(client):
    assert client.post("/tts/", json={"text": ""}).status_code == 400


def test_classifier_info(client):
    resp = client.get("/classifier/info")
    assert resp.status_code == 200
    assert resp.json()["classifier_info"]["type"] == "fake"


def test_classifier_switch_valid(client):
    resp = client.post("/classifier/switch", json={"type": "llm"})
    assert resp.status_code == 200
    assert client.fakes["classifier"].switched_to is not None


def test_classifier_switch_invalid(client):
    resp = client.post("/classifier/switch", json={"type": "bogus"})
    assert resp.status_code == 400


def test_clear_cache_clears_both(client):
    resp = client.post("/classifier/clear-cache")
    assert resp.status_code == 200
    assert client.fakes["classifier"].caches_cleared
    assert client.fakes["assistant"].nlu_cache_cleared


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_root_serves_client(client):
    resp = client.get("/")
    assert resp.status_code == 200
