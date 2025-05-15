import logging # Added
import traceback # Added for detailed error logging
from fastapi import FastAPI, HTTPException, Body, File, UploadFile, Request # Added Request
from fastapi.responses import FileResponse, JSONResponse # Added JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import tempfile # Ensure tempfile is imported
import base64 # Ensure base64 is imported
from typing import Optional, Dict, Any # Ensure these are imported

# Import your custom modules
from .audio_processing import stt
from .nlu import intent_classifier
from .audio_processing import tts
from .core import reply_generator
from .database import operations as db_ops

from pydantic import BaseModel

# --- 1. Setup Structured Logging ---
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler()]) # Logs to console
logger = logging.getLogger(__name__)

# --- Pydantic Models (ensure they are defined correctly) ---
class STTResponse(BaseModel): # Assuming this was missing or defined elsewhere
    transcribed_text: str

class TextToSpeechRequest(BaseModel):
    text: str

class NLURequest(BaseModel):
    text: str

class NLUResponse(BaseModel):
    intent: str
    entities: Optional[Dict[str, Any]] = None
    confidence: Optional[float] = None
    text: str

class ReplyRequest(BaseModel): # Assuming this might be the input for /reply if NLUResponse is not directly used
    intent: str
    entities: Optional[Dict[str, Any]] = None
    text: str # Original text for logging or context

class ReplyResponse(BaseModel):
    reply_text: str

app = FastAPI()

# --- 2. Custom Exception Handlers ---
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.error(f"HTTPException: {exc.status_code} - {exc.detail} for {request.url.path}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "details": None},
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    error_trace = traceback.format_exc()
    logger.error(f"Unhandled Exception for {request.url.path}: {exc}\nTraceback:\n{error_trace}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error", "details": str(exc)},
    )

# CORS Middleware (as before)
origins = [
    "http://localhost", "http://localhost:8080",
    "http://127.0.0.1", "http://127.0.0.1:8080",
    "null",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins, allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    logger.info("FastAPI Application Startup...")
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_data: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_data.filename}, content type: {audio_data.content_type}")
        
        # Process UploadFile: save to temp, read bytes, base64 encode
        # This matches the previous logic for handling UploadFile with stt.py expecting base64 URI
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_data.filename)[1] or ".webm") as tmp_upload_file:
            tmp_upload_file.write(await audio_data.read())
            temp_file_path = tmp_upload_file.name
        
        with open(temp_file_path, 'rb') as f_audio:
            audio_bytes_for_b64 = f_audio.read()
        
        base64_encoded_data = base64.b64encode(audio_bytes_for_b64).decode('utf-8')
        full_base64_data_uri = f"data:{audio_data.content_type or 'audio/webm'};base64,{base64_encoded_data}"

        logger.info("Sending audio data to STT service...")
        transcribed_text = await stt.transcribe_audio_data(full_base64_data_uri)
        logger.info(f"STT result: {transcribed_text}")
        return STTResponse(transcribed_text=transcribed_text)
    
    except Exception as e: # Catch specific exceptions if possible, e.g., STT specific errors
        logger.error(f"Error in STT endpoint: {e}", exc_info=True) # exc_info=True logs traceback
        # The generic_exception_handler will catch this if not re-raised as HTTPException
        # Or, raise a specific HTTPException:
        raise HTTPException(status_code=500, detail=f"Error during speech-to-text processing: {str(e)}")
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
                logger.info(f"Cleaned up temp STT file: {temp_file_path}")
            except Exception as e_clean:
                logger.error(f"Error cleaning up temp STT file {temp_file_path}: {e_clean}")

@app.post("/nlu/", response_model=NLUResponse)
async def natural_language_understanding(request: NLURequest):
    try:
        logger.info(f"NLU request for text: '{request.text}'")
        intent, entities, confidence = intent_classifier.classify_intent_and_extract_entities(request.text)
        logger.info(f"NLU result - Intent: {intent}, Entities: {entities}, Confidence: {confidence}")
        return NLUResponse(text=request.text, intent=intent, entities=entities, confidence=confidence)
    except Exception as e:
        logger.error(f"Error in NLU endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during NLU processing: {str(e)}")

@app.post("/tts/", response_class=FileResponse)
async def text_to_speech_endpoint(request: TextToSpeechRequest):
    temp_audio_file_path = None
    try:
        logger.info(f"TTS request for text: '{request.text}'")
        temp_audio_file_path = await tts.convert_text_to_speech(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        # FileResponse will handle cleanup of the temp file if `background` task is set up correctly
        # or if tts.convert_text_to_speech returns a path that should be cleaned by caller.
        # For simplicity, if tts.convert_text_to_speech creates a temp file that it doesn't clean,
        # we might need to manage its lifecycle or use BackgroundTasks for cleanup.
        # Assuming tts.py's temp file is handled or short-lived.
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(nlu_data: NLURequest): # Changed from NLUResponse to NLURequest for input consistency, or define a specific ReplyRequest model
    try:
        logger.info(f"Reply request for NLU data: Intent='{nlu_data.intent}', Entities='{nlu_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        # Assuming nlu_data now matches the NLUResponse structure from /nlu output
        # If /reply is called with the direct output of /nlu, then nlu_data: NLUResponse is correct.
        # For consistency, let's assume client sends what /nlu returned, so nlu_data: NLUResponse is fine.
        # The Pydantic model for the body of /reply should be NLUResponse then.
        # Correcting the type hint for nlu_data if it's the full NLU output:
        # async def handle_reply(nlu_data: NLUResponse):

        response_text = await reply_generator.generate_response_text(
            intent=nlu_data.intent,
            entities=nlu_data.entities, # This now comes from NLUResponse
            staff_available=staff_is_available
        )
        logger.info(f"Generated reply: '{response_text}'")
        
        db_ops.log_call(
            client_intent=nlu_data.intent,
            staff_available=staff_is_available,
            response_given=response_text,
            # audio_file_path=None # Optional: path to recorded audio if saved
        )
        logger.info("Call logged to database.")
        return ReplyResponse(reply_text=response_text)
    except Exception as e:
        logger.error(f"Error in Reply endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error generating reply: {str(e)}")

# Ensure Pydantic models used in endpoints are all defined, e.g. STTResponse
# If STTResponse was meant to be: class STTResponse(BaseModel): transcribed_text: str
# Make sure it's defined before its first use in @app.post("/stt/", response_model=STTResponse)

# Example: If client/script.js sends the output of /nlu to /reply, then /reply should expect NLUResponse:
# @app.post("/reply/", response_model=ReplyResponse)
# async def handle_reply(nlu_data: NLUResponse): # This matches client/script.js logic
# ... rest of the /reply endpoint logic ...