"""Twilio voice webhooks: token issuance, call routing, and the multi-turn
recording loop. Flow logic preserved from the original main.py, now composed
from the telephony / conversation / assistant services.
"""

import logging
import traceback

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse
from twilio.twiml.voice_response import Dial, VoiceResponse

from server.dependencies import get_assistant, get_conversation_store, get_db_ops
from server.models import TokenRequest
from server.services import telephony
from server.services.assistant import AssistantService
from server.services.conversation import (
    ConversationStore,
    get_recording_length,
    should_continue_conversation,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _escape_xml(text: str) -> str:
    """Escape only the characters that break TwiML (&, <, >)."""
    if not text:
        return text
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _require_valid_signature(request: Request, form_data: dict) -> None:
    signature = request.headers.get("X-Twilio-Signature")
    if not telephony.is_valid_twilio_request(str(request.url), form_data, signature):
        raise HTTPException(status_code=403, detail="Invalid Twilio signature")


def _append_record(response: VoiceResponse, request: Request, recording_length: int) -> None:
    host = request.headers.get("host", "localhost:8000")
    recording_url = f"{telephony.base_url_for_host(host)}/voice/recording"
    response.record(
        action=recording_url,
        method="POST",
        max_length=recording_length,
        finish_on_key="#",
        play_beep=False,
        timeout=8,
    )


@router.post("/token")
async def get_twilio_token(request: TokenRequest = None):
    try:
        jwt_token = telephony.generate_access_token(request.identity if request else None)
        return {"token": jwt_token}
    except RuntimeError as e:
        logger.error(str(e))
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Error generating Twilio token: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Could not generate Twilio token: {str(e)}")


@router.post("/voice")
async def handle_voice(request: Request):
    form_data = dict(await request.form())
    _require_valid_signature(request, form_data)
    logger.info(f"TwiML /voice called. Form data: {form_data}")

    response = VoiceResponse()
    to_target = form_data.get("To")

    if to_target and to_target != "client:assistant":
        # Dial an external client or phone number.
        dial = Dial()
        if to_target.startswith("client:"):
            dial.client(to_target[7:])
        else:
            dial.number(to_target)
        response.append(dial)
    else:
        # Either the browser softphone (client:assistant) or a direct call:
        # greet and start recording.
        response.say("Hello! You are now connected to the Call Assistant. Please speak your request.")
        response.pause(length=1)
        _append_record(response, request, get_recording_length(turn_count=0))

    twiml = str(response)
    logger.info(f"Returning TwiML: {twiml}")
    return PlainTextResponse(twiml, media_type="text/xml")


@router.post("/voice/recording")
async def handle_voice_recording(
    request: Request,
    assistant: AssistantService = Depends(get_assistant),
    conversations: ConversationStore = Depends(get_conversation_store),
    db_ops=Depends(get_db_ops),
):
    """Process one recorded turn and reply with TwiML, continuing the dialogue."""
    form_data = dict(await request.form())
    _require_valid_signature(request, form_data)

    recording_url = form_data.get("RecordingUrl")
    call_sid = form_data.get("CallSid")

    conversations.cleanup_expired()
    conv_state = conversations.get(call_sid)
    conv_state["turn_count"] += 1

    response = VoiceResponse()

    if not recording_url:
        logger.warning("No recording URL provided")
        response.say(_escape_xml("I'm sorry, no recording was received. Please try again."))
        conversations.drop(call_sid)
        return PlainTextResponse(str(response), media_type="text/xml")

    try:
        audio_bytes = telephony.download_recording(recording_url)
        if audio_bytes is None:
            response.say(_escape_xml("I'm sorry, there was an issue processing your request. Please try again."))
            conversations.drop(call_sid)
            return PlainTextResponse(str(response), media_type="text/xml")

        # STT (with graceful fallbacks for empty/failed transcription)
        try:
            transcribed_text = await assistant.transcribe(audio_bytes)
            if not transcribed_text or len(transcribed_text.strip()) < 2:
                logger.warning(f"Transcription too short/empty: '{transcribed_text}'")
                transcribed_text = "I didn't catch that"
        except Exception as stt_error:
            logger.error(f"STT transcription failed: {stt_error}")
            transcribed_text = "I'm having trouble hearing you"

        # NLU (low-confidence -> unclear)
        try:
            intent, entities, confidence = await assistant.classify(transcribed_text)
            if confidence < 0.2:
                logger.warning(f"Low confidence: {confidence}")
                intent, entities = "unclear_request", {}
        except Exception as nlu_error:
            logger.error(f"NLU processing failed: {nlu_error}")
            intent, entities, confidence = "unclear_request", {}, 0.1

        conv_state["context"].append({
            "turn": conv_state["turn_count"],
            "user_text": transcribed_text,
            "intent": intent,
            "entities": entities,
            "confidence": confidence,
        })

        staff_is_available = db_ops.get_staff_availability()
        response_text = await assistant.generate_reply(
            intent=intent, user_text=transcribed_text,
            entities=entities, staff_available=staff_is_available,
        )
        logger.info(f"Generated response: {response_text}")

        continue_convo = should_continue_conversation(intent, conv_state["turn_count"])

        # Log on the first turn or the final turn.
        if conv_state["turn_count"] == 1 or not continue_convo:
            db_ops.log_call(
                client_intent=intent,
                staff_available=staff_is_available,
                response_given=response_text,
            )

        response.say(_escape_xml(response_text))
        response.pause(length=1)

        if continue_convo:
            if intent in ["greeting", "general_inquiry"]:
                response.say(_escape_xml("Is there anything specific I can help you with?"))
            elif intent in ["question", "request_info"]:
                response.say(_escape_xml("Do you have any other questions?"))
            elif intent in ["complaint", "technical_issue"]:
                response.say(_escape_xml("Is there anything else about this issue I can help clarify?"))
            else:
                response.say(_escape_xml("Is there anything else I can help you with?"))
            _append_record(
                response, request,
                get_recording_length(conv_state["previous_intent"], conv_state["turn_count"]),
            )
        else:
            logger.info(f"Ending conversation for {call_sid} after {conv_state['turn_count']} turns")
            response.say(_escape_xml("Thank you for calling. Have a great day!"))
            conversations.drop(call_sid)

        conv_state["previous_intent"] = intent

    except Exception as e:
        logger.error(f"Error processing voice recording: {e}")
        logger.error(traceback.format_exc())
        response.say(_escape_xml("I'm sorry, there was an error processing your request. Please try again."))
        conversations.drop(call_sid)

    return PlainTextResponse(str(response), media_type="text/xml")
