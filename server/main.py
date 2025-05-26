import logging # Added
import traceback # Added for detailed error logging
from fastapi import FastAPI, HTTPException, Body, File, UploadFile, Request # Added Request
from fastapi.responses import FileResponse, JSONResponse # Added JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
import tempfile # Ensure tempfile is imported
import base64 # Ensure base64 is imported
from typing import Optional, Dict, Any # Ensure these are imported
from pathlib import Path # Add this import

# Import your custom modules
from .audio_processing import stt
from .nlu import intent_classifier
from .audio_processing import tts
from .core import reply_generator
from .database import operations as db_ops

from pydantic import BaseModel
from fastapi.openapi.docs import get_swagger_ui_html

# --- 1. Setup Structured Logging ---
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler()]) # Logs to console
logger = logging.getLogger(__name__)

# --- Pydantic Models (ensure they are defined correctly) ---
class STTResponse(BaseModel): # Assuming this was missing or defined elsewhere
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

class ReplyRequest(BaseModel): # This model is used if client constructs a new request for /reply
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
# Assuming main.py is in server/main.py, so __file__ gives its path.
# Path(__file__) is c:\Users\abidm\Call Assistant\server\main.py
# .parent is c:\Users\abidm\Call Assistant\server
# .parent.parent is c:\Users\abidm\Call Assistant (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

# Mount the public directory to serve static files like your CSS
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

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
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        # Save the uploaded file temporarily because stt.py expects a file path
        # You could also pass audio_file.file (a SpooledTemporaryFile) directly if stt.py is adapted
        # For now, let's save it to ensure compatibility with the existing stt.py structure after modification
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service...")
        # The stt.transcribe_audio_data will need to be updated to accept a file path
        # or be able to handle the raw bytes directly from UploadFile.
        # For this example, we'll assume stt.transcribe_audio_file is a new/modified function
        # that takes a file path.
        transcribed_text = await stt.transcribe_audio_file(temp_file_path) # Modified to pass file path
        logger.info(f"STT result: {transcribed_text}")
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
        # Corrected function name below
        temp_audio_file_path = await tts.text_to_speech_file(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest): # Changed to use ReplyRequest
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text, # Pass the user_text here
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
from fastapi.openapi.docs import get_swagger_ui_html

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
# Assuming main.py is in server/main.py, so __file__ gives its path.
# Path(__file__) is c:\Users\abidm\Call Assistant\server\main.py
# .parent is c:\Users\abidm\Call Assistant\server
# .parent.parent is c:\Users\abidm\Call Assistant (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

# Mount the public directory to serve static files like your CSS
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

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
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        # Save the uploaded file temporarily because stt.py expects a file path
        # You could also pass audio_file.file (a SpooledTemporaryFile) directly if stt.py is adapted
        # For now, let's save it to ensure compatibility with the existing stt.py structure after modification
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service...")
        # The stt.transcribe_audio_data will need to be updated to accept a file path
        # or be able to handle the raw bytes directly from UploadFile.
        # For this example, we'll assume stt.transcribe_audio_file is a new/modified function
        # that takes a file path.
        transcribed_text = await stt.transcribe_audio_file(temp_file_path) # Modified to pass file path
        logger.info(f"STT result: {transcribed_text}")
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
        # Corrected function name below
        temp_audio_file_path = await tts.text_to_speech_file(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest): # Changed to use ReplyRequest
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text, # Pass the user_text here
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
from fastapi.openapi.docs import get_swagger_ui_html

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
# Assuming main.py is in server/main.py, so __file__ gives its path.
# Path(__file__) is c:\Users\abidm\Call Assistant\server\main.py
# .parent is c:\Users\abidm\Call Assistant\server
# .parent.parent is c:\Users\abidm\Call Assistant (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

# Mount the public directory to serve static files like your CSS
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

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
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        # Save the uploaded file temporarily because stt.py expects a file path
        # You could also pass audio_file.file (a SpooledTemporaryFile) directly if stt.py is adapted
        # For now, let's save it to ensure compatibility with the existing stt.py structure after modification
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service...")
        # The stt.transcribe_audio_data will need to be updated to accept a file path
        # or be able to handle the raw bytes directly from UploadFile.
        # For this example, we'll assume stt.transcribe_audio_file is a new/modified function
        # that takes a file path.
        transcribed_text = await stt.transcribe_audio_file(temp_file_path) # Modified to pass file path
        logger.info(f"STT result: {transcribed_text}")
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
        # Corrected function name below
        temp_audio_file_path = await tts.text_to_speech_file(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest): # Changed to use ReplyRequest
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text, # Pass the user_text here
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
from fastapi.openapi.docs import get_swagger_ui_html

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
# Assuming main.py is in server/main.py, so __file__ gives its path.
# Path(__file__) is c:\Users\abidm\Call Assistant\server\main.py
# .parent is c:\Users\abidm\Call Assistant\server
# .parent.parent is c:\Users\abidm\Call Assistant (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

# Mount the public directory to serve static files like your CSS
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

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
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        # Save the uploaded file temporarily because stt.py expects a file path
        # You could also pass audio_file.file (a SpooledTemporaryFile) directly if stt.py is adapted
        # For now, let's save it to ensure compatibility with the existing stt.py structure after modification
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service...")
        # The stt.transcribe_audio_data will need to be updated to accept a file path
        # or be able to handle the raw bytes directly from UploadFile.
        # For this example, we'll assume stt.transcribe_audio_file is a new/modified function
        # that takes a file path.
        transcribed_text = await stt.transcribe_audio_file(temp_file_path) # Modified to pass file path
        logger.info(f"STT result: {transcribed_text}")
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
        # Corrected function name below
        temp_audio_file_path = await tts.text_to_speech_file(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest): # Changed to use ReplyRequest
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text, # Pass the user_text here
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
from fastapi.openapi.docs import get_swagger_ui_html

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
# Assuming main.py is in server/main.py, so __file__ gives its path.
# Path(__file__) is c:\Users\abidm\Call Assistant\server\main.py
# .parent is c:\Users\abidm\Call Assistant\server
# .parent.parent is c:\Users\abidm\Call Assistant (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

# Mount the public directory to serve static files like your CSS
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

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
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        # Save the uploaded file temporarily because stt.py expects a file path
        # You could also pass audio_file.file (a SpooledTemporaryFile) directly if stt.py is adapted
        # For now, let's save it to ensure compatibility with the existing stt.py structure after modification
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service...")
        # The stt.transcribe_audio_data will need to be updated to accept a file path
        # or be able to handle the raw bytes directly from UploadFile.
        # For this example, we'll assume stt.transcribe_audio_file is a new/modified function
        # that takes a file path.
        transcribed_text = await stt.transcribe_audio_file(temp_file_path) # Modified to pass file path
        logger.info(f"STT result: {transcribed_text}")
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
        # Corrected function name below
        temp_audio_file_path = await tts.text_to_speech_file(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest): # Changed to use ReplyRequest
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text, # Pass the user_text here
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
from fastapi.openapi.docs import get_swagger_ui_html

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
# Assuming main.py is in server/main.py, so __file__ gives its path.
# Path(__file__) is c:\Users\abidm\Call Assistant\server\main.py
# .parent is c:\Users\abidm\Call Assistant\server
# .parent.parent is c:\Users\abidm\Call Assistant (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

# Mount the public directory to serve static files like your CSS
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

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
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        # Save the uploaded file temporarily because stt.py expects a file path
        # You could also pass audio_file.file (a SpooledTemporaryFile) directly if stt.py is adapted
        # For now, let's save it to ensure compatibility with the existing stt.py structure after modification
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service...")
        # The stt.transcribe_audio_data will need to be updated to accept a file path
        # or be able to handle the raw bytes directly from UploadFile.
        # For this example, we'll assume stt.transcribe_audio_file is a new/modified function
        # that takes a file path.
        transcribed_text = await stt.transcribe_audio_file(temp_file_path) # Modified to pass file path
        logger.info(f"STT result: {transcribed_text}")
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
        # Corrected function name below
        temp_audio_file_path = await tts.text_to_speech_file(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest): # Changed to use ReplyRequest
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text, # Pass the user_text here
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
from fastapi.openapi.docs import get_swagger_ui_html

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
# Assuming main.py is in server/main.py, so __file__ gives its path.
# Path(__file__) is c:\Users\abidm\Call Assistant\server\main.py
# .parent is c:\Users\abidm\Call Assistant\server
# .parent.parent is c:\Users\abidm\Call Assistant (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

# Mount the public directory to serve static files like your CSS
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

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
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        # Save the uploaded file temporarily because stt.py expects a file path
        # You could also pass audio_file.file (a SpooledTemporaryFile) directly if stt.py is adapted
        # For now, let's save it to ensure compatibility with the existing stt.py structure after modification
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service...")
        # The stt.transcribe_audio_data will need to be updated to accept a file path
        # or be able to handle the raw bytes directly from UploadFile.
        # For this example, we'll assume stt.transcribe_audio_file is a new/modified function
        # that takes a file path.
        transcribed_text = await stt.transcribe_audio_file(temp_file_path) # Modified to pass file path
        logger.info(f"STT result: {transcribed_text}")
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
        # Corrected function name below
        temp_audio_file_path = await tts.text_to_speech_file(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest): # Changed to use ReplyRequest
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text, # Pass the user_text here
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
from fastapi.openapi.docs import get_swagger_ui_html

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
# Assuming main.py is in server/main.py, so __file__ gives its path.
# Path(__file__) is c:\Users\abidm\Call Assistant\server\main.py
# .parent is c:\Users\abidm\Call Assistant\server
# .parent.parent is c:\Users\abidm\Call Assistant (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

# Mount the public directory to serve static files like your CSS
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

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
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        # Save the uploaded file temporarily because stt.py expects a file path
        # You could also pass audio_file.file (a SpooledTemporaryFile) directly if stt.py is adapted
        # For now, let's save it to ensure compatibility with the existing stt.py structure after modification
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service...")
        # The stt.transcribe_audio_data will need to be updated to accept a file path
        # or be able to handle the raw bytes directly from UploadFile.
        # For this example, we'll assume stt.transcribe_audio_file is a new/modified function
        # that takes a file path.
        transcribed_text = await stt.transcribe_audio_file(temp_file_path) # Modified to pass file path
        logger.info(f"STT result: {transcribed_text}")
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
        # Corrected function name below
        temp_audio_file_path = await tts.text_to_speech_file(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest): # Changed to use ReplyRequest
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text, # Pass the user_text here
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
from fastapi.openapi.docs import get_swagger_ui_html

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
# Assuming main.py is in server/main.py, so __file__ gives its path.
# Path(__file__) is c:\Users\abidm\Call Assistant\server\main.py
# .parent is c:\Users\abidm\Call Assistant\server
# .parent.parent is c:\Users\abidm\Call Assistant (project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DIR = PROJECT_ROOT / "public"

# Mount the public directory to serve static files like your CSS
if PUBLIC_DIR.is_dir(): # Check if the directory actually exists before mounting
    app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    logger.info(f"Mounted static files from {PUBLIC_DIR}")
else:
    logger.error(f"Public directory not found at {PUBLIC_DIR}. Static files for Swagger UI dark theme will not be served.")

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
    stt.load_model()  # Pre-load Whisper model
    tts.initialize_tts_engine() # Initialize TTS engine
    logger.info("Startup complete.")

@app.get("/")
async def read_root():
    logger.info("Root endpoint '/' accessed.")
    return {"message": "Welcome to the Voice Assistant API"}

@app.post("/stt/", response_model=STTResponse)
async def speech_to_text(audio_file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received audio file for STT: {audio_file.filename}")
        
        # Save the uploaded file temporarily because stt.py expects a file path
        # You could also pass audio_file.file (a SpooledTemporaryFile) directly if stt.py is adapted
        # For now, let's save it to ensure compatibility with the existing stt.py structure after modification
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.filename)[1] or '.webm') as tmp_upload:
            content = await audio_file.read()
            tmp_upload.write(content)
            temp_file_path = tmp_upload.name
        
        logger.info(f"Audio file saved temporarily to {temp_file_path}")
        logger.info("Sending audio file path to STT service...")
        # The stt.transcribe_audio_data will need to be updated to accept a file path
        # or be able to handle the raw bytes directly from UploadFile.
        # For this example, we'll assume stt.transcribe_audio_file is a new/modified function
        # that takes a file path.
        transcribed_text = await stt.transcribe_audio_file(temp_file_path) # Modified to pass file path
        logger.info(f"STT result: {transcribed_text}")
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
        # Corrected function name below
        temp_audio_file_path = await tts.text_to_speech_file(request.text)
        if not temp_audio_file_path or not os.path.exists(temp_audio_file_path):
            logger.error("TTS service failed to generate audio file.")
            raise HTTPException(status_code=500, detail="TTS failed to generate audio file.")
        
        logger.info(f"TTS audio generated: {temp_audio_file_path}")
        return FileResponse(path=temp_audio_file_path, media_type='audio/wav', filename="speech.wav")
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}", exc_info=True)
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
             # Attempt to clean up if error occurs before FileResponse takes over
            try: os.remove(temp_audio_file_path) 
            except Exception as e_clean: logger.error(f"Error cleaning TTS temp file {temp_audio_file_path}: {e_clean}")
        raise HTTPException(status_code=500, detail=f"Error during text-to-speech processing: {str(e)}")

@app.post("/reply/", response_model=ReplyResponse)
async def handle_reply(request_data: ReplyRequest): # Changed to use ReplyRequest
    try:
        logger.info(f"Reply request: Intent='{request_data.intent}', User Text='{request_data.user_text}', Entities='{request_data.entities}'")
        staff_is_available = db_ops.get_staff_availability()
        logger.info(f"Staff availability: {staff_is_available}")
        
        response_text = await reply_generator.generate_response_text(
            intent=request_data.intent,
            user_text=request_data.user_text, # Pass the user_text here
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