"""Reply generation, TTS, and the combined process-audio endpoint."""

import base64
import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from server.dependencies import get_assistant, get_db_ops
from server.models import (
    GenerateReplyRequest,
    ReplyRequest,
    ReplyResponse,
    TextToSpeechRequest,
)
from server.services.assistant import AssistantService

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/reply/", response_model=ReplyResponse)
async def handle_reply(
    request_data: ReplyRequest,
    assistant: AssistantService = Depends(get_assistant),
    db_ops=Depends(get_db_ops),
):
    try:
        staff_is_available = db_ops.get_staff_availability()
        response_text = await assistant.generate_reply(
            intent=request_data.intent,
            user_text=request_data.user_text,
            entities=request_data.entities,
            staff_available=staff_is_available,
        )
        db_ops.log_call(
            client_intent=request_data.intent,
            staff_available=staff_is_available,
            response_given=response_text,
        )
        return ReplyResponse(reply_text=response_text)
    except Exception as e:
        logger.error(f"Error in Reply endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error generating reply: {str(e)}")


@router.post("/generate-reply/", response_model=ReplyResponse)
async def generate_reply_endpoint(
    request_data: GenerateReplyRequest,
    assistant: AssistantService = Depends(get_assistant),
):
    try:
        response_text = await assistant.generate_reply(
            intent=request_data.intent,
            user_text=request_data.user_text,
            entities=request_data.entities,
            staff_available=request_data.staff_available,
        )
        return ReplyResponse(reply_text=response_text)
    except Exception as e:
        logger.error(f"Error in Generate Reply endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error generating reply: {str(e)}")


@router.post("/tts/")
async def text_to_speech_endpoint(
    request: TextToSpeechRequest, assistant: AssistantService = Depends(get_assistant)
):
    if not request.text:
        raise HTTPException(status_code=400, detail="No text provided")
    try:
        audio = await assistant.synthesize(request.text)
        if not audio:
            raise HTTPException(status_code=500, detail="Failed to generate speech")
        return {"text": request.text, "audio": base64.b64encode(audio).decode("utf-8")}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in TTS: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/process-audio/")
async def process_audio_endpoint(
    audio: UploadFile = File(...), assistant: AssistantService = Depends(get_assistant)
):
    """Full STT -> NLU -> reply -> TTS round trip for the conversation-test UI."""
    try:
        turn = await assistant.process_audio(await audio.read())
        if not turn.transcribed_text:
            return {
                "transcription": "",
                "intent": "unclear",
                "entities": [],
                "confidence": 0.0,
                "response": "I'm sorry, I couldn't hear you clearly. Could you please repeat that?",
                "audio_response": "",
            }
        audio_b64 = base64.b64encode(turn.audio_bytes).decode("utf-8") if turn.audio_bytes else None
        return {
            "transcription": turn.transcribed_text,
            "intent": turn.intent,
            "confidence": turn.confidence,
            "entities": turn.entities,
            "response": turn.reply_text,
            "audio_response": audio_b64,
        }
    except Exception as e:
        logger.error(f"Error processing audio: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
