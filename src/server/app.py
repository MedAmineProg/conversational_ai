"""Application factory + lifespan.

`create_app()` wires middleware, static mounts, and routers, and installs a
lifespan that builds the model-backed singletons ONCE at startup and stores
them on `app.state` (nothing loads a model at import time). Entry point is
`python -m server` (see __main__.py), which serves `server.app:app`.
"""

import logging
import sys
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Load .env before anything reads settings.
load_dotenv()

# On Windows the console code page (often cp1252) can't encode the emoji used
# in log messages and would crash the logging call; force UTF-8.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

from server.paths import CLIENT_DIR, PUBLIC_DIR
from server.routers import health, nlu, pages, realtime, reply, stt, voice


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("FastAPI application startup...")
    app.state.start_time = time.time()

    # Database
    try:
        from server.database.db_setup import init_database
        init_database()
        logger.info("Database tables verified/created")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")

    # Models: STT + TTS
    from server.audio_processing.stt import load_model as load_stt_model
    from server.audio_processing.tts import initialize_tts_engine
    load_stt_model()
    initialize_tts_engine()

    # Intent classifier (builds + loads ALBERT here, at startup, not at import)
    from server.nlu.classifier_config import get_classifier_manager
    classifier = get_classifier_manager()
    try:
        logger.info(f"🚀 Intent classifier ready (type: {classifier.get_classifier_info()['type']})")
    except Exception as e:
        logger.warning(f"⚠️  Could not initialize intent classifier: {e}")

    # LLM integration for richer replies (falls back to templates on failure)
    from server.core import reply_generator
    try:
        await reply_generator.initialize_llm_integration()
        logger.info("✅ LLM integration initialized")
    except Exception as e:
        logger.warning(f"⚠️  LLM integration failed to initialize: {e}; using templates")

    # Assemble the channel-agnostic services onto app.state.
    from server.services.assistant import build_default_assistant
    from server.services.conversation import ConversationStore
    app.state.classifier_manager = classifier
    app.state.assistant = build_default_assistant(classifier)
    app.state.conversation_store = ConversationStore()

    # Warm the response cache.
    try:
        from server.core.response_preloader import preload_common_responses
        stats = await preload_common_responses("pyttsx3")
        logger.info(f"✅ Response preloading complete: {stats['successfully_preloaded']}/{stats['total_responses']}")
    except Exception as e:
        logger.warning(f"Response preloading failed: {e}")

    logger.info("Startup complete.")
    yield
    logger.info("Application shutdown.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Call Assistant API",
        version="1.0.0",
        lifespan=lifespan,
        swagger_ui_parameters={"tryItOutEnabled": True, "persistAuthorization": True},
        swagger_ui_css_url="/public/dark-swagger.css",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost",
            "http://localhost:8080",
            "http://127.0.0.1:5500",
            "null",  # file:// origin
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Static mounts (best-effort; log rather than crash if a dir is missing).
    if PUBLIC_DIR.is_dir():
        app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")
    else:
        logger.error(f"Public directory not found at {PUBLIC_DIR}")
    if CLIENT_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=CLIENT_DIR), name="static")
    else:
        logger.error(f"Client directory not found at {CLIENT_DIR}")

    for module in (pages, health, nlu, stt, reply, voice, realtime):
        app.include_router(module.router)

    return app


app = create_app()
