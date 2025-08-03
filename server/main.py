import logging
import traceback
from fastapi import FastAPI, HTTPException, Body, File, UploadFile, Request, WebSocket, WebSocketDisconnect # Added WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse # Added PlainTextResponse for TwiML
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
import tempfile
import base64
from typing import Optional, Dict, Any
from pathlib import Path
from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant
from twilio.twiml.voice_response import VoiceResponse, Dial

# Import your custom modules
# Use the new byte-streaming functions
from audio_processing.stt import transcribe_audio_bytes, transcribe_audio_file, load_model as load_stt_model 
from nlu import enhanced_intent_classifier as intent_classifier
# Use the new byte-streaming functions
from audio_processing.tts import text_to_speech_bytes, text_to_speech_file, initialize_tts_engine
from core import reply_generator
from database import operations as db_ops

from pydantic import BaseModel
from fastapi.openapi.docs import get_swagger_ui_html

# --- 1. Setup Structured Logging ---
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler()]) # Logs to console
logger = logging.getLogger(__name__)

# --- Twilio Configuration ---
# Make sure to set these environment variables in your system
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID")
TWILIO_API_KEY_SID = os.environ.get("TWILIO_API_KEY_SID")
TWILIO_API_KEY_SECRET = os.environ.get("TWILIO_API_KEY_SECRET")
# This is the TwiML App SID you created in the Twilio console
TWILIO_TWIML_APP_SID = os.environ.get("TWILIO_TWIML_APP_SID") 
# A unique identity for the client (e.g., username, or a generated ID)
CLIENT_IDENTITY = "browser_client_user" 
# --------------------------------------------------------------------------------------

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
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"
CLIENT_DIR = PROJECT_ROOT / "client"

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
    load_stt_model()  # Pre-load Whisper model using the renamed import
    initialize_tts_engine() # Initialize TTS engine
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

@app.post("/")
async def root_post_redirect(request: Request):
    logger.warning("POST request received at root '/'. Redirecting to '/voice' endpoint.")
    # Log the form data for debugging
    form_data = await request.form()
    logger.info(f"Form data received at root: {dict(form_data)}")
    
    # Create TwiML response that redirects to the correct endpoint
    response = VoiceResponse()
    response.redirect('/voice', method='POST')
    
    return PlainTextResponse(str(response), media_type="application/xml")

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
        # Using the original file-based TTS function here
        temp_audio_file_path = await text_to_speech_file(request.text)
        logger.info(f"TTS audio saved to {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type="audio/wav", filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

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
        
        response.record(
            action=recording_url,  # Full URL for the recording endpoint
            method="POST",
            max_length=30,  # Maximum recording length in seconds
            finish_on_key="#",  # Allow caller to finish with #
            play_beep=True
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
        
        response.record(
            action=recording_url,  # Full URL for the recording endpoint
            method="POST",
            max_length=30,  # Maximum recording length in seconds
            finish_on_key="#",  # Allow caller to finish with #
            play_beep=True
        )

    return PlainTextResponse(str(response), media_type='application/xml')


@app.post("/voice/recording")
async def handle_voice_recording(request: Request):
    """Handle recorded audio from Twilio voice calls"""
    logger.info(f"=== VOICE RECORDING ENDPOINT HIT ===")
    logger.info(f"Request method: {request.method}")
    logger.info(f"Request URL: {request.url}")
    logger.info(f"Request headers: {dict(request.headers)}")
    
    form_data = await request.form()
    logger.info(f"Voice recording endpoint called. Form data keys: {list(form_data.keys())}")
    logger.info(f"Full form data: {dict(form_data)}")
    
    recording_url = form_data.get("RecordingUrl")
    call_sid = form_data.get("CallSid")
    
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
                # Process the audio with STT
                transcribed_text = await transcribe_audio_bytes(audio_response.content)
                logger.info(f"Transcribed text: {transcribed_text}")
                
                # Process with NLU
                intent, entities, confidence = intent_classifier.classify_intent_and_extract_entities(transcribed_text)
                logger.info(f"Intent: {intent}, Entities: {entities}, Confidence: {confidence}")
                
                # Generate response
                staff_is_available = db_ops.get_staff_availability()
                response_text = await reply_generator.generate_response_text(
                    intent=intent,
                    user_text=transcribed_text,
                    entities=entities,
                    staff_available=staff_is_available
                )
                logger.info(f"Generated response: {response_text}")
                
                # Log the call
                db_ops.log_call(
                    client_intent=intent,
                    staff_available=staff_is_available,
                    response_given=response_text
                )
                
                # Speak the response back to the caller
                response.say(response_text)
                response.pause(length=1)
                response.say("Thank you for calling. Have a great day!")
                
            else:
                logger.error(f"Failed to download recording: {audio_response.status_code}")
                response.say("I'm sorry, there was an issue processing your request. Please try again.")
                
        except Exception as e:
            logger.error(f"Error processing voice recording: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(f"Error traceback: {traceback.format_exc()}")
            response.say("I'm sorry, there was an error processing your request. Please try again.")
    else:
        logger.warning("No recording URL provided")
        response.say("I'm sorry, no recording was received. Please try again.")
    
    return PlainTextResponse(str(response), media_type='application/xml')


@app.websocket("/ws/audio")
async def websocket_audio_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection established for audio streaming.")
    # Buffer to accumulate audio chunks if needed, especially for STT
    # audio_buffer = bytearray()
    try:
        while True:
            audio_chunk_bytes = await websocket.receive_bytes()
            if not audio_chunk_bytes:
                continue
            
            logger.info(f"Received audio chunk of {len(audio_chunk_bytes)} bytes via WebSocket.")
            
            # 1. Process with STT (using the new byte-based function)
            #    Consider if you need to accumulate more data before transcribing for better accuracy.
            #    For now, we process each chunk as it arrives.
            transcribed_text = await transcribe_audio_bytes(audio_chunk_bytes)
            
            if transcribed_text and transcribed_text.strip():
                logger.info(f"STT (WebSocket): Transcribed text: '{transcribed_text}'")
                
                # 2. Generate Reply (using your existing core logic)
                #    This might involve NLU first if your reply_generator expects intent/entities
                #    For simplicity, let's assume generate_reply can take raw text for now.
                #    You might need to adapt this part based on your reply_generator's needs.
                
                # Optional: NLU step if needed by reply_generator
                # intent, entities, confidence = intent_classifier.classify_intent_and_extract_entities(transcribed_text)
                # logger.info(f"NLU (WebSocket) - Intent: {intent}, Entities: {entities}")
                # assistant_reply_text = await reply_generator.generate_reply(intent=intent, user_text=transcribed_text, entities=entities)
                
                # Simpler: direct text to reply generator (adapt as needed)
                assistant_reply_text = await reply_generator.generate_reply(user_text=transcribed_text) 
                logger.info(f"Reply Generator (WebSocket): Assistant reply: '{assistant_reply_text}'")
                
                # 3. Convert reply to Speech (TTS - using new byte-based function)
                if assistant_reply_text:
                    tts_audio_bytes = await text_to_speech_bytes(assistant_reply_text)
                    
                    if tts_audio_bytes:
                        # 4. Send TTS audio back to client
                        await websocket.send_bytes(tts_audio_bytes)
                        logger.info(f"Sent {len(tts_audio_bytes)} bytes of TTS audio back via WebSocket.")
                    else:
                        logger.warning("TTS (WebSocket): Generated empty audio bytes.")
                else:
                    logger.info("Reply Generator (WebSocket): Generated empty reply, nothing to TTS.")
            else:
                # logger.info("STT (WebSocket): No text transcribed from audio chunk (silence or noise).")
                pass # No transcription, so no reply needed for this chunk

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


# Duplicate endpoints removed - using the original definitions above


if __name__ == "__main__":
    import uvicorn
    # Ensure environment variables are loaded if you use a .env file and run directly
    # from dotenv import load_dotenv
    # load_dotenv()
    logger.info("Starting Uvicorn server for Call Assistant API...")
    uvicorn.run(app, host="0.0.0.0", port=8000)