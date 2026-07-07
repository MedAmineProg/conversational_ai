import logging
import sys
import traceback
import html

from dotenv import load_dotenv
load_dotenv()  # Load src/server/.env (gitignored) before any os.environ.get() calls below

# Many modules log with emoji (🚀, ✅, ⚠️, ...). On Windows, stdout/stderr
# default to the console's code page (often cp1252), which can't encode them
# and crashes the print/log call outright. Force UTF-8 so those calls just work.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

def escape_xml_minimal(text: str) -> str:
    """Custom XML escaping that only escapes essential characters (&, <, >) for TwiML.
    Leaves apostrophes and quotes as they are since they don't break XML parsing
    in the context of TwiML Say elements.
    """
    if not text:
        return text
    return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
from fastapi import FastAPI, HTTPException, Body, File, UploadFile, Request, WebSocket, WebSocketDisconnect # Added WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse # Added PlainTextResponse for TwiML
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
import tempfile
import base64
import hashlib
import time
from typing import Optional, Dict, Any
from pathlib import Path
from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant
from twilio.twiml.voice_response import VoiceResponse, Dial

# Import your custom modules
# Use the new byte-streaming functions
from server.audio_processing.stt import transcribe_audio_bytes, transcribe_audio_file, load_model as load_stt_model
# Use the new LLM-powered intent classifier
from server.nlu.classifier_config import get_classifier_manager
# Use the new byte-streaming functions
from server.audio_processing.tts import text_to_speech_bytes, text_to_speech_file, text_to_speech_bytes_async, initialize_tts_engine
from server.core import reply_generator
from server.core.response_preloader import preload_common_responses, get_preload_stats
from server.database import operations as db_ops
from server.database.db_setup import init_database

from pydantic import BaseModel
from fastapi.openapi.docs import get_swagger_ui_html

# --- 1. Setup Structured Logging ---
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler()]) # Logs to console
logger = logging.getLogger(__name__)

# NB: the intent classifier is built lazily (get_classifier_manager) and warmed
# up in startup_event — not at import time — so importing this module doesn't
# load the ALBERT model.

# --- Twilio Configuration (from central settings; see server/config.py) ---
from server.config import get_settings
_settings = get_settings()
TWILIO_ACCOUNT_SID = _settings.twilio_account_sid
TWILIO_API_KEY_SID = _settings.twilio_api_key_sid
TWILIO_API_KEY_SECRET = _settings.twilio_api_key_secret
# This is the TwiML App SID you created in the Twilio console
TWILIO_TWIML_APP_SID = _settings.twilio_twiml_app_sid
# A unique identity for the client (e.g., username, or a generated ID)
CLIENT_IDENTITY = "browser_client_user"
# --------------------------------------------------------------------------------------

# --- Response Cache ---
# Simple in-memory cache for NLU responses
response_cache = {}
CACHE_TTL = 3600  # 1 hour cache TTL

# --- Conversation State ---
# Track conversation state for multi-turn dialogues
conversation_state = {}  # Store by CallSid
CONVERSATION_TIMEOUT = 300  # 5 minutes timeout for conversations

def get_cache_key(text: str) -> str:
    """Generate cache key from text"""
    return hashlib.md5(text.lower().strip().encode()).hexdigest()

def is_cache_valid(timestamp: float) -> bool:
    """Check if cache entry is still valid"""
    return time.time() - timestamp < CACHE_TTL

def get_conversation_state(call_sid: str) -> Dict[str, Any]:
    """Get or create conversation state for a call"""
    if call_sid not in conversation_state:
        conversation_state[call_sid] = {
            'turn_count': 0,
            'previous_intent': None,
            'context': [],
            'start_time': time.time()
        }
    return conversation_state[call_sid]

def cleanup_old_conversations():
    """Remove expired conversation states"""
    current_time = time.time()
    expired_calls = [
        call_sid for call_sid, state in conversation_state.items()
        if current_time - state['start_time'] > CONVERSATION_TIMEOUT
    ]
    for call_sid in expired_calls:
        del conversation_state[call_sid]

def get_recording_length(previous_intent: str = None, turn_count: int = 0) -> int:
    """Determine recording length based on context"""
    if turn_count == 0:  # First turn
        return 15
    elif previous_intent in ['greeting', 'yes_no_question', 'confirmation']:
        return 8  # Short responses expected
    elif previous_intent in ['complex_request', 'complaint', 'technical_issue']:
        return 20  # Longer explanations expected
    else:
        return 12  # Default for follow-up

def should_continue_conversation(intent: str, turn_count: int) -> bool:
    """Determine if conversation should continue"""
    if turn_count >= 5:  # Limit conversation length
        return False
    
    # Continue for these intents
    continue_intents = [
        'greeting', 'question', 'request_info', 'clarification',
        'yes_no_question', 'follow_up', 'partial_request'
    ]
    
    # End conversation for these intents
    end_intents = [
        'goodbye', 'thank_you', 'complaint_resolved', 'transfer_request',
        'emergency', 'satisfied'
    ]
    
    if intent in end_intents:
        return False
    elif intent in continue_intents:
        return True
    else:
        return turn_count < 3  # Default: continue for first few turns

# --- Pydantic Models (ensure they are defined correctly) ---
class STTResponse(BaseModel):
    transcribed_text: str

# Remove or comment out STTRequestData, as it's no longer needed for this endpoint
# class STTRequestData(BaseModel): 
#     audio_data: str

class TextToSpeechRequest(BaseModel):
    text: str

class NLURequest(BaseModel):
    text: str

class NLUResponse(BaseModel):
    intent: str
    entities: Optional[Dict[str, Any]] = None
    confidence: Optional[float] = None
    text: str # This is the original transcribed text from STT, passed through NLU

class ReplyRequest(BaseModel):
    intent: str
    user_text: str # Add this field to carry the original transcribed text
    entities: Optional[Dict[str, Any]] = None
    # text: str # This field was a bit ambiguous, user_text is clearer

class GenerateReplyRequest(BaseModel):
    intent: str
    user_text: str
    entities: Optional[Dict[str, Any]] = None
    staff_available: Optional[bool] = True

class ReplyResponse(BaseModel):
    reply_text: str

app = FastAPI(
    title="Call Assistant API", 
    version="1.0.0",
    # docs_url=None, # If you want to completely customize /docs route later
    # redoc_url=None,
    swagger_ui_parameters={
        "tryItOutEnabled": True,
        "persistAuthorization": True,
        # "syntaxHighlight.theme": "monokai", # Example syntax highlight theme
        # If your Swagger UI version supports a direct dark theme parameter, use it here.
        # e.g., "theme": "dark" or similar, check Swagger UI docs for your version.
    },
    swagger_ui_css_url="/public/dark-swagger.css" # Link to your custom CSS
)

# Add CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://localhost:8080", # Example: If your frontend runs on this port
        "http://127.0.0.1:5500", # For Live Server in VS Code
        "null"  # Allow requests from 'null' origin (file:// protocol)
    ],
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# --- Define the path to the project root and public directory ---
# PROJECT_ROOT resolves to src/ (two levels up from this file).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLIENT_DIR = PROJECT_ROOT / "client"
# The Swagger UI dark theme CSS lives at the repo root's assets/public/, not src/public.
PUBLIC_DIR = PROJECT_ROOT.parent / "assets" / "public"

# Mount static files for Swagger UI dark theme
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

# Mount client static files
if CLIENT_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=CLIENT_DIR), name="static")
    logger.info(f"Mounted client static files from {CLIENT_DIR}")
else:
    logger.error(f"Client directory not found at {CLIENT_DIR}. Client files will not be served.")

# Example of how you might serve custom Swagger UI CSS (more involved)
# @app.get("/docs", include_in_schema=False)
# async def custom_swagger_ui_html():
#     return get_swagger_ui_html(
#         openapi_url=app.openapi_url,
#         title=app.title + " - Swagger UI",
#         swagger_css_url="/path/to/your/custom_dark_swagger.css" # You'd host this CSS file
#     )

@app.on_event("startup")
async def startup_event():
    logger.info("FastAPI Application Startup...")
    app.state.start_time = time.time()  # Track startup time for uptime calculation

    try:
        init_database()
        logger.info("Database tables verified/created")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")

    load_stt_model()  # Pre-load Whisper model using the renamed import
    initialize_tts_engine() # Initialize TTS engine

    # Warm up the intent classifier (builds the manager + loads ALBERT now,
    # at startup, rather than lazily on the first request).
    try:
        classifier_info = get_classifier_manager().get_classifier_info()
        logger.info(f"🚀 Intent classifier ready (type: {classifier_info['type']})")
    except Exception as e:
        logger.warning(f"⚠️  Could not initialize intent classifier: {e}")

    # Initialize LLM integration for enhanced responses
    try:
        await reply_generator.initialize_llm_integration()
        logger.info("✅ LLM integration initialized successfully")
    except Exception as e:
        logger.warning(f"⚠️ LLM integration failed to initialize: {e}")
        logger.info("📝 System will use template-based responses as fallback")
    
    # Preload common responses for faster delivery
    try:
        logger.info("🚀 Starting response preloading...")
        preload_stats = await preload_common_responses("pyttsx3")
        logger.info(f"✅ Response preloading complete: {preload_stats['successfully_preloaded']}/{preload_stats['total_responses']} responses cached")
    except Exception as e:
        logger.warning(f"Response preloading failed: {e}")
    
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    # Serve the main HTML file
    html_file = CLIENT_DIR / "index.html"
    if html_file.exists():
        return FileResponse(html_file)
    else:
        logger.error(f"index.html not found at {html_file}")
        return {"message": "Welcome to the Voice Assistant API - Client files not found"}

@app.get("/conversation-test.html")
async def conversation_test():
    logger.info("Conversation test endpoint accessed.")
    # Serve the conversation test HTML file
    html_file = CLIENT_DIR / "conversation-test.html"
    if html_file.exists():
        return FileResponse(html_file)
    else:
        logger.error(f"conversation-test.html not found at {html_file}")
        return {"message": "Conversation test file not found"}

@app.get("/test.html")
async def twilio_test():
    logger.info("Twilio test endpoint accessed.")
    # Serve the Twilio test HTML file
    html_file = CLIENT_DIR / "test.html"
    if html_file.exists():
        return FileResponse(html_file)
    else:
        logger.error(f"test.html not found at {html_file}")
        return {"message": "Twilio test file not found"}

@app.post("/")
async def root_post_redirect(request: Request):
    logger.warning("POST request received at root '/'. Redirecting to '/voice' endpoint.")
    # Log the form data for debugging
    form_data = await request.form()
    logger.info(f"Form data received at root: {dict(form_data)}")
    
    # Create TwiML response that redirects to the correct endpoint
    response = VoiceResponse()
    response.redirect('/voice', method='POST')
    
    return PlainTextResponse(str(response), media_type="text/xml")

class TokenRequest(BaseModel):
    identity: Optional[str] = None

@app.post("/token") # Or @app.get("/token") if you prefer
async def get_twilio_token(request: Optional[TokenRequest] = None):
    if not all([TWILIO_ACCOUNT_SID, TWILIO_API_KEY_SID, TWILIO_API_KEY_SECRET, TWILIO_TWIML_APP_SID]):
        logger.error("Twilio credentials not configured on server.")
        raise HTTPException(status_code=500, detail="Twilio credentials not configured on server.")

    # Use provided identity or default
    client_identity = (request.identity if request and request.identity else CLIENT_IDENTITY) or "default_user"
    
    try:
        logger.info(f"Generating Twilio token for identity: {client_identity}")
        # Create an Access Token
        token = AccessToken(TWILIO_ACCOUNT_SID, TWILIO_API_KEY_SID, TWILIO_API_KEY_SECRET, identity=client_identity)

        # Create a Voice grant for this token
        voice_grant = VoiceGrant(
            outgoing_application_sid=TWILIO_TWIML_APP_SID,
            # incoming_allow=True, # Set to True if you want this client to receive incoming calls to this identity
        )
        token.add_grant(voice_grant)

        jwt_token = token.to_jwt()
        logger.info("Successfully generated Twilio token.")
        # Return the token as a JSON response
        return {"token": jwt_token}
    except Exception as e:
        logger.error(f"Error generating Twilio token: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Could not generate Twilio token: {str(e)}")

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service (file-based)...")
        # Using the original file-based transcription function here
        transcribed_text = await transcribe_audio_file(temp_file_path)
        logger.info(f"STT result (file-based): {transcribed_text}")
        return STTResponse(transcribed_text=transcribed_text)
    
    except Exception as e:
        logger.error(f"Error in STT endpoint: {e}", exc_info=True)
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
        
        # Check cache first
        cache_key = get_cache_key(request.text)
        if cache_key in response_cache:
            cached_data, timestamp = response_cache[cache_key]
            if is_cache_valid(timestamp):
                logger.info(f"Cache hit for text: '{request.text}'")
                return cached_data
            else:
                # Remove expired cache entry
                del response_cache[cache_key]
        
        # Process request if not in cache or cache expired
        intent, entities, confidence = await get_classifier_manager().classify_intent_and_extract_entities(request.text)
        logger.info(f"NLU result - Intent: {intent}, Entities: {entities}, Confidence: {confidence:.3f}")
        
        # Create response
        response = NLUResponse(text=request.text, intent=intent, entities=entities, confidence=confidence)
        
        # Cache the response
        response_cache[cache_key] = (response, time.time())
        logger.info(f"Response cached for text: '{request.text}'")
        
        return response
    except Exception as e:
        logger.error(f"Error in NLU endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during NLU processing: {str(e)}")

# Removed duplicate TTS endpoint - using the JSON-based one for frontend compatibility

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest):
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text,
            entities=request_data.entities,
            staff_available=staff_is_available
        )
        logger.info(f"Generated reply: '{response_text}'")
        
        db_ops.log_call(
            client_intent=request_data.intent,
            staff_available=staff_is_available,
            response_given=response_text,
            # audio_file_path=None # Optional: path to recorded audio if saved
        )
        logger.info("Call logged to database.")
        return ReplyResponse(reply_text=response_text)
    except Exception as e:
        logger.error(f"Error in Reply endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error generating reply: {str(e)}")

@app.post("/generate-reply/", response_model=ReplyResponse)
async def generate_reply_endpoint(request_data: GenerateReplyRequest):
    try:
        logger.info(f"Generate reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}', Staff Available='{request_data.staff_available}'")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text,
            entities=request_data.entities,
            staff_available=request_data.staff_available
        )
        logger.info(f"Generated reply: '{response_text}'")
        
        return ReplyResponse(reply_text=response_text)
    except Exception as e:
        logger.error(f"Error in Generate Reply endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error generating reply: {str(e)}")

# Ensure Pydantic models used in endpoints are all defined, e.g. STTResponse
# If STTResponse was meant to be: class STTResponse(BaseModel): transcribed_text: str
# Make sure it's defined before its first use in @app.post("/stt/", response_model=STTResponse)

# Example: If client/script.js sends the output of /nlu to /reply, then /reply should expect NLUResponse:
# @app.post("/reply/", response_model=ReplyResponse)
# async def handle_reply(nlu_data: NLUResponse): # This matches client/script.js logic
# ... rest of the /reply endpoint logic ...


# Duplicate token endpoint removed - using the first one with better error handling

# This is a basic TwiML response for outbound calls initiated by the client SDK.
# It tells Twilio what to do when the client calls out via the TwiML App.
# You'll likely want to make this more dynamic based on the 'To' parameter.
@app.post("/voice") # This path should match your TwiML App's Voice Request URL
async def handle_voice(request_form: Request): # FastAPI will parse form data if sent by Twilio
    logger.info(f"=== VOICE ENDPOINT HIT ===")
    logger.info(f"Request method: {request_form.method}")
    logger.info(f"Request URL: {request_form.url}")
    logger.info(f"Request headers: {dict(request_form.headers)}")
    
    form_data = await request_form.form()
    logger.info(f"TwiML /voice endpoint called. Form data: {form_data}")
    response = VoiceResponse()

    # If your client-side `device.connect({ params: { To: "your_target" }})` sends a 'To' parameter,
    # Twilio includes it in the request to this TwiML endpoint.
    # You can use it to Dial a number or another client.
    to_target = form_data.get("To")

    if to_target and to_target == "client:assistant":
        logger.info(f"TwiML /voice: Connecting to call assistant for target: {to_target}")
        # For the call assistant, we want to establish a call that can handle audio
        response.say("Hello! You are now connected to the Call Assistant. Please speak your request.")
        # Add a pause to allow the greeting to play
        response.pause(length=1)
        # Record the caller's speech for processing
        # Get the host from the request to build the full URL
        host = request_form.headers.get("host", "localhost:8000")
        protocol = "https" if "ngrok" in host else "http"
        recording_url = f"{protocol}://{host}/voice/recording"
        
        # Use dynamic recording length for first turn
        recording_length = get_recording_length(turn_count=0)
        
        response.record(
            action=recording_url,  # Full URL for the recording endpoint
            method="POST",
            max_length=recording_length,  # Dynamic recording length
            finish_on_key="#",  # Allow caller to finish with #
            play_beep=False,  # No beep for natural conversation
            timeout=8  # Give users more time to respond
        )
    elif to_target:
        logger.info(f"TwiML /voice: Dialing external target: {to_target}")
        dial = Dial(caller_id=os.environ.get("TWILIO_CALLER_ID")) # Optional: Your Twilio Number as Caller ID
        # Check if it's a client or a number
        if to_target.startswith("client:"):
            dial.client(to_target[7:]) # remove "client:" prefix
        else:
            dial.number(to_target)
        response.append(dial)
    else:
        logger.info("TwiML /voice: Direct phone call detected. Connecting to call assistant.")
        # For direct phone calls to the Twilio number, connect to the call assistant
        response.say("Hello! You are now connected to the Call Assistant. Please speak your request.")
        # Add a pause to allow the greeting to play
        response.pause(length=1)
        # Record the caller's speech for processing
        # Get the host from the request to build the full URL
        host = request_form.headers.get("host", "localhost:8000")
        protocol = "https" if "ngrok" in host else "http"
        recording_url = f"{protocol}://{host}/voice/recording"
        
        # Use dynamic recording length for first turn
        recording_length = get_recording_length(turn_count=0)
        
        response.record(
            action=recording_url,  # Full URL for the recording endpoint
            method="POST",
            max_length=recording_length,  # Dynamic recording length
            finish_on_key="#",  # Allow caller to finish with #
            play_beep=False,  # No beep for natural conversation
            timeout=8  # Give users more time to respond
        )

    # Debug: Log the TwiML response being returned
    twiml_response = str(response)
    logger.info(f"Returning TwiML response: {twiml_response}")
    return PlainTextResponse(twiml_response, media_type='text/xml')


@app.post("/voice/recording")
async def handle_voice_recording(request: Request):
    """Handle recorded audio from Twilio voice calls with multi-turn conversation"""
    logger.info(f"=== VOICE RECORDING ENDPOINT HIT ===")
    logger.info(f"Request method: {request.method}")
    logger.info(f"Request URL: {request.url}")
    logger.info(f"Request headers: {dict(request.headers)}")
    
    form_data = await request.form()
    logger.info(f"Voice recording endpoint called. Form data keys: {list(form_data.keys())}")
    logger.info(f"Full form data: {dict(form_data)}")
    
    recording_url = form_data.get("RecordingUrl")
    call_sid = form_data.get("CallSid")
    
    # Clean up old conversations periodically
    cleanup_old_conversations()
    
    # Get or create conversation state
    conv_state = get_conversation_state(call_sid)
    conv_state['turn_count'] += 1
    
    response = VoiceResponse()
    
    if recording_url:
        logger.info(f"Processing recording from call {call_sid}: {recording_url}")
        try:
            # Download and process the recording with authentication
            import requests
            from requests.auth import HTTPBasicAuth
            
            # Use Account SID and Auth Token for authentication
            # If Auth Token is not available, use API Key credentials
            if os.environ.get("TWILIO_AUTH_TOKEN"):
                auth = HTTPBasicAuth(TWILIO_ACCOUNT_SID, os.environ.get("TWILIO_AUTH_TOKEN"))
            else:
                # Use API Key credentials as fallback
                auth = HTTPBasicAuth(TWILIO_API_KEY_SID, TWILIO_API_KEY_SECRET)
            
            audio_response = requests.get(recording_url, auth=auth)
            logger.info(f"Recording download status: {audio_response.status_code}")
            
            if audio_response.status_code == 200:
                # Process the audio with STT with better error handling
                try:
                    transcribed_text = await transcribe_audio_bytes(audio_response.content)
                    logger.info(f"Transcribed text: {transcribed_text}")
                    
                    # Check if transcription is empty or too short
                    if not transcribed_text or len(transcribed_text.strip()) < 2:
                        logger.warning(f"Transcription too short or empty: '{transcribed_text}'")
                        transcribed_text = "I didn't catch that"
                        
                except Exception as stt_error:
                    logger.error(f"STT transcription failed: {str(stt_error)}")
                    transcribed_text = "I'm having trouble hearing you"
                
                # Process with NLU with fallback handling
                try:
                    intent, entities, confidence = await get_classifier_manager().classify_intent_and_extract_entities(transcribed_text)
                    logger.info(f"Intent: {intent}, Entities: {entities}, Confidence: {confidence:.3f}")
                    
                    # If confidence is very low, treat as unclear request
                    if confidence < 0.2:
                        logger.warning(f"Low confidence transcription: {confidence}")
                        intent = "unclear_request"
                        entities = {}
                        
                except Exception as nlu_error:
                    logger.error(f"NLU processing failed: {str(nlu_error)}")
                    intent = "unclear_request"
                    entities = {}
                    confidence = 0.1
                
                # Update conversation context
                conv_state['context'].append({
                    'turn': conv_state['turn_count'],
                    'user_text': transcribed_text,
                    'intent': intent,
                    'entities': entities,
                    'confidence': confidence
                })
                
                # Generate response with conversation context
                staff_is_available = db_ops.get_staff_availability()
                response_text = await reply_generator.generate_response_text(
                    intent=intent,
                    user_text=transcribed_text,
                    entities=entities,
                    staff_available=staff_is_available
                )
                logger.info(f"Generated response: {response_text}")
                
                # Log the call (only on first turn or final turn)
                if conv_state['turn_count'] == 1 or not should_continue_conversation(intent, conv_state['turn_count']):
                    db_ops.log_call(
                        client_intent=intent,
                        staff_available=staff_is_available,
                        response_given=response_text
                    )
                
                # Speak the response back to the caller (escape XML characters)
                escaped_response_text = escape_xml_minimal(response_text)
                response.say(escaped_response_text)
                response.pause(length=1)
                
                # Determine if conversation should continue
                if should_continue_conversation(intent, conv_state['turn_count']):
                    # Continue conversation
                    logger.info(f"Continuing conversation for call {call_sid}, turn {conv_state['turn_count']}")
                    
                    # Add appropriate follow-up prompt based on intent
                    if intent in ['greeting', 'general_inquiry']:
                        response.say(escape_xml_minimal("Is there anything specific I can help you with?"))
                    elif intent in ['question', 'request_info']:
                        response.say(escape_xml_minimal("Do you have any other questions?"))
                    elif intent in ['complaint', 'technical_issue']:
                        response.say(escape_xml_minimal("Is there anything else about this issue I can help clarify?"))
                    else:
                        response.say(escape_xml_minimal("Is there anything else I can help you with?"))
                    
                    # Set up next recording with dynamic length
                    host = request.headers.get("host", "localhost:8000")
                    protocol = "https" if "ngrok" in host else "http"
                    recording_url = f"{protocol}://{host}/voice/recording"
                    
                    recording_length = get_recording_length(conv_state['previous_intent'], conv_state['turn_count'])
                    
                    response.record(
                        action=recording_url,
                        method="POST",
                        max_length=recording_length,
                        finish_on_key="#",
                        play_beep=False,
                        timeout=8  # Give users more time to respond
                    )
                else:
                    # End conversation
                    logger.info(f"Ending conversation for call {call_sid} after {conv_state['turn_count']} turns")
                    response.say(escape_xml_minimal("Thank you for calling. Have a great day!"))
                    # Clean up conversation state
                    if call_sid in conversation_state:
                        del conversation_state[call_sid]
                
                # Update previous intent for next turn
                conv_state['previous_intent'] = intent
                
            else:
                logger.error(f"Failed to download recording: {audio_response.status_code}")
                response.say(escape_xml_minimal("I'm sorry, there was an issue processing your request. Please try again."))
                # Clean up conversation state on error
                if call_sid in conversation_state:
                    del conversation_state[call_sid]
                
        except Exception as e:
            logger.error(f"Error processing voice recording: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Error traceback: {traceback.format_exc()}")
            response.say(escape_xml_minimal("I'm sorry, there was an error processing your request. Please try again."))
            # Clean up conversation state on error
            if call_sid in conversation_state:
                del conversation_state[call_sid]
    else:
        logger.warning("No recording URL provided")
        response.say(escape_xml_minimal("I'm sorry, no recording was received. Please try again."))
        # Clean up conversation state on error
        if call_sid in conversation_state:
            del conversation_state[call_sid]
    
    # Debug: Log the TwiML response being returned
    twiml_response = str(response)
    logger.info(f"Recording endpoint returning TwiML response: {twiml_response}")
    return PlainTextResponse(twiml_response, media_type='text/xml')


@app.websocket("/ws/audio")
async def websocket_audio_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection established for audio streaming.")
    
    # Optimized audio buffer for better real-time processing
    audio_buffer = bytearray()
    buffer_threshold = 32000  # Process when buffer reaches ~2 seconds of audio (16kHz)
    silence_counter = 0
    max_silence_chunks = 5  # Process buffer after 5 silent chunks
    
    try:
        while True:
            audio_chunk_bytes = await websocket.receive_bytes()
            if not audio_chunk_bytes:
                continue
            
            logger.debug(f"Received audio chunk of {len(audio_chunk_bytes)} bytes via WebSocket.")
            
            # Add to buffer for better STT accuracy
            audio_buffer.extend(audio_chunk_bytes)
            
            # Check if we should process the buffer
            should_process = (
                len(audio_buffer) >= buffer_threshold or  # Buffer is large enough
                silence_counter >= max_silence_chunks     # Enough silence detected
            )
            
            if should_process and len(audio_buffer) > 8000:  # Minimum audio size
                logger.info(f"Processing audio buffer of {len(audio_buffer)} bytes")
                
                # Process buffered audio with STT
                try:
                    transcribed_text = await transcribe_audio_bytes(bytes(audio_buffer))
                    
                    if transcribed_text and transcribed_text.strip():
                        logger.info(f"STT (WebSocket): Transcribed text: '{transcribed_text}'")
                        
                        # Process with NLU and generate reply in parallel
                        import asyncio
                        
                        # Create tasks for parallel processing
                        nlu_task = asyncio.create_task(
                            get_classifier_manager().classify_intent_and_extract_entities(transcribed_text)
                        )
                        
                        # Wait for NLU result
                        intent, entities, confidence = await nlu_task
                        logger.info(f"NLU (WebSocket) - Intent: {intent}, Confidence: {confidence:.3f}")
                        
                        # Generate reply
                        staff_available = db_ops.get_staff_availability()
                        assistant_reply_text = await reply_generator.generate_response_text(
                            intent=intent,
                            user_text=transcribed_text,
                            entities=entities,
                            staff_available=staff_available
                        )
                        logger.info(f"Reply Generator (WebSocket): Assistant reply: '{assistant_reply_text}'")
                        
                        # Convert reply to speech (TTS with caching)
                        if assistant_reply_text:
                            tts_audio_bytes = await text_to_speech_bytes_async(assistant_reply_text)
                            
                            if tts_audio_bytes:
                                # Compress audio for faster transmission
                                try:
                                    import gzip
                                    compressed_audio = gzip.compress(tts_audio_bytes)
                                    compression_ratio = len(compressed_audio) / len(tts_audio_bytes)
                                    
                                    # Send compressed audio with header indicating compression
                                    header = b'GZIP' + len(compressed_audio).to_bytes(4, 'big')
                                    await websocket.send_bytes(header + compressed_audio)
                                    logger.info(f"Sent {len(compressed_audio)} bytes (compressed from {len(tts_audio_bytes)}, ratio: {compression_ratio:.2f}) of TTS audio back via WebSocket.")
                                except Exception as compress_error:
                                    logger.warning(f"Audio compression failed, sending uncompressed: {compress_error}")
                                    await websocket.send_bytes(tts_audio_bytes)
                                    logger.info(f"Sent {len(tts_audio_bytes)} bytes of TTS audio back via WebSocket.")
                            else:
                                logger.warning("TTS (WebSocket): Generated empty audio bytes.")
                        else:
                            logger.info("Reply Generator (WebSocket): Generated empty reply, nothing to TTS.")
                    else:
                        silence_counter += 1
                        logger.debug(f"STT (WebSocket): No text transcribed, silence counter: {silence_counter}")
                        
                except Exception as stt_error:
                    logger.error(f"STT processing error: {stt_error}")
                
                # Clear buffer after processing
                audio_buffer.clear()
                silence_counter = 0
            
            # Prevent buffer from growing too large
            if len(audio_buffer) > buffer_threshold * 3:  # 6 seconds max
                logger.warning("Audio buffer too large, clearing oldest data")
                audio_buffer = audio_buffer[buffer_threshold:]
                silence_counter = 0

    except WebSocketDisconnect:
        logger.info("Client disconnected from WebSocket.")
    except Exception as e:
        logger.error(f"WebSocket Error: {e}", exc_info=True)
        # Attempt to close WebSocket gracefully on server-side error
        try:
            await websocket.close(code=1011) # Internal Error
        except RuntimeError:
            pass # Connection might already be closed
    finally:
        logger.info("WebSocket connection closed.")


# Additional endpoints for conversation testing

@app.post("/process-audio/")
async def process_audio_endpoint(audio: UploadFile = File(...)):
    """Process uploaded audio file for conversation testing"""
    try:
        # Read audio file
        audio_content = await audio.read()
        
        # Transcribe audio
        transcribed_text = await transcribe_audio_bytes(audio_content)
        
        if not transcribed_text or not transcribed_text.strip():
            logger.warning(f"Empty transcription result for audio of {len(audio_content)} bytes")
            # Return a more helpful response instead of failing completely
            return {
                "transcribed_text": "",
                "intent": "unclear",
                "entities": [],
                "confidence": 0.0,
                "reply_text": "I'm sorry, I couldn't hear you clearly. Could you please repeat that?",
                "reply_audio": ""
            }
        
        logger.info(f"Audio processing - Transcribed: '{transcribed_text}'")
        
        # Process with NLU
        intent, entities, confidence = await get_classifier_manager().classify_intent_and_extract_entities(transcribed_text)
        logger.info(f"Audio processing - Intent: {intent}, Confidence: {confidence:.3f}")
        
        # Generate reply
        assistant_reply = await reply_generator.generate_response_text(
            intent=intent,
            user_text=transcribed_text,
            entities=entities,
            staff_available=True
        )
        
        # Generate TTS audio
        tts_audio_bytes = await text_to_speech_bytes_async(assistant_reply)
        audio_base64 = None
        if tts_audio_bytes:
            audio_base64 = base64.b64encode(tts_audio_bytes).decode('utf-8')
        
        return {
            "transcription": transcribed_text,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "response": assistant_reply,
            "audio_response": audio_base64
        }
        
    except Exception as e:
        logger.error(f"Error processing audio: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/tts/")
async def text_to_speech_endpoint(request: dict = Body(...)):
    """Convert text to speech for testing"""
    try:
        text = request.get('text', '')
        if not text:
            raise HTTPException(status_code=400, detail="No text provided")
        
        # Generate TTS audio
        tts_audio_bytes = await text_to_speech_bytes_async(text)
        
        if not tts_audio_bytes:
            raise HTTPException(status_code=500, detail="Failed to generate speech")
        
        audio_base64 = base64.b64encode(tts_audio_bytes).decode('utf-8')
        
        return {
            "text": text,
            "audio": audio_base64
        }
        
    except Exception as e:
        logger.error(f"Error in TTS: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/classifier/info")
async def get_classifier_info():
    """Get information about the current intent classifier configuration"""
    try:
        info = get_classifier_manager().get_classifier_info()
        return {
            "status": "success",
            "classifier_info": info
        }
    except Exception as e:
        logger.error(f"Error getting classifier info: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting classifier info: {str(e)}")

@app.post("/classifier/switch")
async def switch_classifier(request: dict = Body(...)):
    """Switch to a different classifier type"""
    try:
        from nlu.classifier_config import ClassifierType
        
        classifier_type = request.get('type')
        if not classifier_type:
            raise HTTPException(status_code=400, detail="Missing 'type' field")
        
        try:
            new_type = ClassifierType(classifier_type.lower())
        except ValueError:
            valid_types = [t.value for t in ClassifierType]
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid classifier type '{classifier_type}'. Valid types: {valid_types}"
            )
        
        get_classifier_manager().switch_classifier(new_type)
        
        return {
            "status": "success",
            "message": f"Switched to {new_type.value} classifier",
            "classifier_info": get_classifier_manager().get_classifier_info()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error switching classifier: {e}")
        raise HTTPException(status_code=500, detail=f"Error switching classifier: {str(e)}")

@app.post("/classifier/clear-cache")
async def clear_classifier_cache():
    """Clear all classifier caches"""
    try:
        get_classifier_manager().clear_caches()
        return {
            "status": "success",
            "message": "All classifier caches cleared"
        }
    except Exception as e:
        logger.error(f"Error clearing classifier cache: {e}")
        raise HTTPException(status_code=500, detail=f"Error clearing cache: {str(e)}")

@app.get("/health")
async def health_check():
    """System health check for testing interface"""
    try:
        # Check if models are loaded by importing and checking global variables
        from audio_processing.stt import model as whisper_model
        from audio_processing.tts import engine as tts_engine
        
        whisper_loaded = whisper_model is not None
        tts_loaded = tts_engine is not None
        nlu_loaded = get_classifier_manager() is not None
        
        # Get LLM status
        llm_status = reply_generator.get_llm_status()
        
        # Get classifier info
        classifier_info = get_classifier_manager().get_classifier_info()
        
        return {
            "status": "healthy",
            "whisper_loaded": whisper_loaded,
            "tts_loaded": tts_loaded,
            "nlu_loaded": nlu_loaded,
            "classifier_info": classifier_info,
            "llm_status": llm_status,
            "uptime": f"{time.time() - app.state.start_time:.1f} seconds" if hasattr(app.state, 'start_time') else "unknown"
        }
        
    except Exception as e:
        logger.error(f"Health check error: {e}")
        
        # Try to get LLM status even during errors
        try:
            llm_status = reply_generator.get_llm_status()
        except:
            llm_status = {"llm_available": False, "error": "Status check failed"}
        
        return {
            "status": "error",
            "error": str(e),
            "whisper_loaded": False,
            "tts_loaded": False,
            "nlu_loaded": False,
            "llm_status": llm_status
        }


if __name__ == "__main__":
    import uvicorn
    # Ensure environment variables are loaded if you use a .env file and run directly
    # from dotenv import load_dotenv
    # load_dotenv()
    logger.info("Starting Uvicorn server for Call Assistant API...")
    uvicorn.run(app, host="0.0.0.0", port=8000)