# tests/test_api.py (create this file and directory)
from fastapi.testclient import TestClient
from server.main import app # Your FastAPI app instance

client = TestClient(app)

def test_nlu_endpoint():
    response = client.post("/nlu/", json={"text": "I want to speak to an agent"})
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "speak_to_agent"
    assert data["text"] == "I want to speak to an agent"

def test_stt_endpoint_mocked(): # More complex, might need mocking STT service
    # This example assumes you have a sample audio file 'test_audio.webm'
    # and that your STT endpoint can process it.
    # You might need to mock the actual stt.transcribe_audio_data call for predictable results.
    # with open("path/to/test_audio.webm", "rb") as f:
    #     response = client.post("/stt/", files={"audio_data": ("test_audio.webm", f, "audio/webm")})
    # assert response.status_code == 200
    # assert "transcribed_text" in response.json()
    pass # Placeholder for more complex STT test