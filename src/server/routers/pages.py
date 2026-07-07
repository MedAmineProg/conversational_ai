"""Serve the static client HTML pages."""

import logging

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse

from server.paths import CLIENT_DIR

logger = logging.getLogger(__name__)
router = APIRouter()


def _serve(filename: str):
    path = CLIENT_DIR / filename
    if path.exists():
        return FileResponse(path, media_type="text/html")
    logger.error(f"Client file not found: {path}")
    return JSONResponse(
        {"message": f"Client file '{filename}' not found"}, status_code=404
    )


@router.get("/")
async def read_root():
    path = CLIENT_DIR / "index.html"
    if path.exists():
        return FileResponse(path)
    logger.error(f"index.html not found at {path}")
    return JSONResponse(
        {"message": "Welcome to the Voice Assistant API - Client files not found"}
    )


@router.get("/conversation-test.html")
async def conversation_test():
    return _serve("conversation-test.html")


@router.get("/test.html")
async def twilio_test():
    return _serve("test.html")
