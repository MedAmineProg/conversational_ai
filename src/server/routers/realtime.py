"""Real-time audio streaming over WebSocket.

Buffers inbound audio, and once enough has accumulated runs the shared
assistant pipeline (STT -> NLU -> reply -> TTS) and streams gzip-compressed
audio back. Flow preserved from the original main.py handler.
"""

import gzip
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)
router = APIRouter()

BUFFER_THRESHOLD = 32000   # ~2s of 16kHz audio
MAX_SILENCE_CHUNKS = 5
MIN_AUDIO_SIZE = 8000


@router.websocket("/ws/audio")
async def websocket_audio_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection established for audio streaming.")
    assistant = websocket.app.state.assistant

    audio_buffer = bytearray()
    silence_counter = 0

    try:
        while True:
            chunk = await websocket.receive_bytes()
            if not chunk:
                continue
            audio_buffer.extend(chunk)

            should_process = (
                len(audio_buffer) >= BUFFER_THRESHOLD or silence_counter >= MAX_SILENCE_CHUNKS
            )
            if should_process and len(audio_buffer) > MIN_AUDIO_SIZE:
                logger.info(f"Processing audio buffer of {len(audio_buffer)} bytes")
                try:
                    text = await assistant.transcribe(bytes(audio_buffer))
                    if text and text.strip():
                        logger.info(f"STT (WebSocket): '{text}'")
                        intent, entities, confidence = await assistant.classify(text)
                        logger.info(f"NLU (WebSocket) - Intent: {intent}, Confidence: {confidence:.3f}")
                        reply_text = await assistant.generate_reply(intent, text, entities)
                        audio = await assistant.synthesize(reply_text)
                        if audio:
                            try:
                                compressed = gzip.compress(audio)
                                header = b"GZIP" + len(compressed).to_bytes(4, "big")
                                await websocket.send_bytes(header + compressed)
                                logger.info(f"Sent {len(compressed)} bytes (compressed from {len(audio)}).")
                            except Exception as compress_error:
                                logger.warning(f"Compression failed, sending raw: {compress_error}")
                                await websocket.send_bytes(audio)
                    else:
                        silence_counter += 1
                except Exception as stt_error:
                    logger.error(f"WebSocket processing error: {stt_error}")

                audio_buffer.clear()
                silence_counter = 0

            if len(audio_buffer) > BUFFER_THRESHOLD * 3:
                logger.warning("Audio buffer too large, trimming oldest data")
                audio_buffer = audio_buffer[BUFFER_THRESHOLD:]
                silence_counter = 0

    except WebSocketDisconnect:
        logger.info("Client disconnected from WebSocket.")
    except Exception as e:
        logger.error(f"WebSocket Error: {e}", exc_info=True)
        try:
            await websocket.close(code=1011)
        except RuntimeError:
            pass
    finally:
        logger.info("WebSocket connection closed.")
