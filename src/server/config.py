"""Central application settings.

A single `pydantic-settings` object is the documented schema for every
environment variable the app reads. Values come from the process environment
(which `main.py` populates from `.env` via python-dotenv at startup).

Access via `get_settings()` — it's `lru_cache`d, so the environment is read
once on first use (after `.env` has been loaded), not at import time.

Provider-specific construction (individual LLM providers in
core/llm_config.py, TTS engines in audio_processing/tts.py) still lives in
those modules and reads the same variables documented here; this object is the
app-level source of truth for the knobs that cross module boundaries.
"""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(case_sensitive=False, extra="ignore")

    # --- NLU ---
    # legacy | enhanced | llm | albert | hybrid
    intent_classifier_type: str = "hybrid"
    # Confidence at/above which the hybrid cascade trusts its tier-2 model and
    # skips the (more expensive) LLM call. Tuned from OOF calibration of the
    # fine-tuned tier (see evaluation/results/finetuned_report.md): 0.65 is the
    # lowest value where the cheap tier matches the LLM's accuracy, cutting LLM
    # escalation from ~72% (at 0.75) to ~59% at equal accuracy. Lower it further
    # (~0.45-0.50) to roughly halve LLM calls at ~1 point accuracy cost.
    hybrid_confidence_threshold: float = 0.65

    # --- Database ---
    database_url: str = "sqlite:///call_assistant.db"

    # --- Review-logging flywheel (opt-in: records user utterances) ---
    # When true, each NLU prediction is appended to a review queue so real
    # in-domain data accumulates for later human labeling + retraining.
    log_nlu_samples: bool = False
    nlu_sample_log_path: str = "data/review_queue.jsonl"

    # --- Twilio (telephony features only) ---
    twilio_account_sid: Optional[str] = None
    twilio_api_key_sid: Optional[str] = None
    twilio_api_key_secret: Optional[str] = None
    twilio_twiml_app_sid: Optional[str] = None
    twilio_auth_token: Optional[str] = None
    twilio_caller_id: Optional[str] = None
    # When true, incoming Twilio webhooks are rejected unless their
    # X-Twilio-Signature validates (needs twilio_auth_token set).
    validate_twilio_signatures: bool = False

    # --- TTS ---
    tts_provider: str = "pyttsx3"
    elevenlabs_api_key: Optional[str] = None

    # --- LLM providers (detailed config in core/llm_config.py) ---
    groq_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    google_ai_api_key: Optional[str] = None
    huggingface_api_key: Optional[str] = None
    ollama_enabled: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
