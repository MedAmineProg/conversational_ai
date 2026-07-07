"""Speech-to-text endpoint."""

import logging
import os
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile

from server.audio_processing.stt import transcribe_audio_file
from server.models import STTResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        suffix = os.path.splitext(audio_file.filename or "")[1] or ".webm"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await audio_file.read())
            temp_file_path = tmp.name

        transcribed_text = await transcribe_audio_file(temp_file_path)
        logger.info(f"STT result: {transcribed_text}")
        return STTResponse(transcribed_text=transcribed_text)
    except Exception as e:
        logger.error(f"Error in STT endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during speech-to-text processing: {str(e)}")
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except OSError as e_clean:
                logger.error(f"Error cleaning up temp STT file {temp_file_path}: {e_clean}")
