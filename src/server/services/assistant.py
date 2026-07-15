"""Channel-agnostic assistant core.

One pipeline — transcribe -> classify -> reply -> synthesize — that the HTTP
routes, the Twilio voice handler, and the WebSocket handler all share, instead
of each re-implementing it. Collaborators are injected so tests can supply
fakes and the app can wire the real (model-backed) implementations at startup.
"""

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class AssistantTurn:
    transcribed_text: str
    intent: str
    entities: Dict[str, Any]
    confidence: float
    reply_text: str
    audio_bytes: Optional[bytes] = None


class AssistantService:
    def __init__(
        self,
        classifier,
        *,
        transcribe_fn: Callable[[bytes], Awaitable[str]],
        reply_fn: Callable[..., Awaitable[str]],
        tts_fn: Callable[[str], Awaitable[bytes]],
        staff_availability_fn: Callable[[], bool],
        cache_ttl: int = 3600,
    ):
        self.classifier = classifier
        self._transcribe = transcribe_fn
        self._reply = reply_fn
        self._tts = tts_fn
        self._staff_availability = staff_availability_fn
        self._cache_ttl = cache_ttl
        self._nlu_cache: Dict[str, Tuple[Tuple[str, Dict[str, Any], float], float]] = {}

    # --- individual stages ---

    async def transcribe(self, audio_bytes: bytes) -> str:
        return await self._transcribe(audio_bytes)

    async def classify(
        self, text: str, previous_intent: Optional[str] = None
    ) -> Tuple[str, Dict[str, Any], float]:
        """Classify intent. Results are cached by text when there's no
        conversational context (mirrors the old /nlu endpoint's cache)."""
        use_cache = previous_intent is None
        if use_cache:
            key = hashlib.md5(text.lower().strip().encode()).hexdigest()
            hit = self._nlu_cache.get(key)
            if hit and (time.time() - hit[1] < self._cache_ttl):
                return hit[0]

        result = await self.classifier.classify_intent_and_extract_entities(text, previous_intent)

        # Opt-in: capture this fresh prediction for the review flywheel.
        try:
            from server.services.sample_logger import log_prediction
            ctype = getattr(getattr(self.classifier, "classifier_type", None), "value", "unknown")
            log_prediction(text, result[0], result[2], ctype)
        except Exception:
            pass

        if use_cache:
            self._nlu_cache[key] = (result, time.time())
        return result

    async def generate_reply(
        self,
        intent: str,
        user_text: str,
        entities: Optional[Dict[str, Any]] = None,
        staff_available: Optional[bool] = None,
    ) -> str:
        if staff_available is None:
            staff_available = self._staff_availability()
        return await self._reply(
            intent=intent, user_text=user_text,
            entities=entities or {}, staff_available=staff_available,
        )

    async def synthesize(self, text: str) -> Optional[bytes]:
        if not text:
            return None
        return await self._tts(text)

    def clear_nlu_cache(self) -> None:
        self._nlu_cache.clear()

    # --- full pipelines ---

    async def process_text(
        self,
        text: str,
        *,
        staff_available: Optional[bool] = None,
        previous_intent: Optional[str] = None,
        with_audio: bool = True,
    ) -> AssistantTurn:
        intent, entities, confidence = await self.classify(text, previous_intent)
        reply_text = await self.generate_reply(intent, text, entities, staff_available)
        audio = await self.synthesize(reply_text) if with_audio else None
        return AssistantTurn(text, intent, entities, confidence, reply_text, audio)

    async def process_audio(
        self, audio_bytes: bytes, *, with_audio: bool = True, **kwargs
    ) -> AssistantTurn:
        text = await self.transcribe(audio_bytes)
        if not text or not text.strip():
            return AssistantTurn("", "unclear", {}, 0.0, "", None)
        return await self.process_text(text, with_audio=with_audio, **kwargs)


def build_default_assistant(classifier) -> AssistantService:
    """Wire the real, model-backed collaborators. Called from the app lifespan."""
    from server.audio_processing.stt import transcribe_audio_bytes
    from server.audio_processing.tts import text_to_speech_bytes_async
    from server.core import reply_generator
    from server.database import operations as db_ops

    return AssistantService(
        classifier,
        transcribe_fn=transcribe_audio_bytes,
        reply_fn=reply_generator.generate_response_text,
        tts_fn=text_to_speech_bytes_async,
        staff_availability_fn=db_ops.get_staff_availability,
    )
