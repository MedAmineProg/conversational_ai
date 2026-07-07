"""Health check endpoint."""

import logging
import time

from fastapi import APIRouter, Depends, Request

from server.core import reply_generator
from server.dependencies import get_classifier

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health")
async def health_check(request: Request, classifier=Depends(get_classifier)):
    """System health check for the testing interfaces."""
    try:
        from server.audio_processing.stt import model as whisper_model
        from server.audio_processing.tts import engine as tts_engine

        llm_status = reply_generator.get_llm_status()
        classifier_info = classifier.get_classifier_info()
        start_time = getattr(request.app.state, "start_time", None)

        return {
            "status": "healthy",
            "whisper_loaded": whisper_model is not None,
            "tts_loaded": tts_engine is not None,
            "nlu_loaded": classifier is not None,
            "classifier_info": classifier_info,
            "llm_status": llm_status,
            "uptime": f"{time.time() - start_time:.1f} seconds" if start_time else "unknown",
        }
    except Exception as e:
        logger.error(f"Health check error: {e}")
        try:
            llm_status = reply_generator.get_llm_status()
        except Exception:
            llm_status = {"llm_available": False, "error": "Status check failed"}
        return {
            "status": "error",
            "error": str(e),
            "whisper_loaded": False,
            "tts_loaded": False,
            "nlu_loaded": False,
            "llm_status": llm_status,
        }
