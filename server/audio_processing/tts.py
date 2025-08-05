import pyttsx3
import io
import asyncio
from fastapi.concurrency import run_in_threadpool
import tempfile # <--- ADD THIS IMPORT
import os # os is used later, ensure it's imported if not already (it is in your _save_to_bytes_sync)

engine = None

def initialize_tts_engine():
    global engine
    if engine is None:
        print("Initializing TTS engine...")
        engine = pyttsx3.init()
        
        # Configure voice properties for more natural speech
        voices = engine.getProperty('voices')
        
        # Try to find a female voice for more pleasant sound
        selected_voice = None
        for voice in voices:
            if 'female' in voice.name.lower() or 'zira' in voice.name.lower() or 'hazel' in voice.name.lower():
                selected_voice = voice
                break
        
        # If no female voice found, use the first available voice
        if selected_voice is None and voices:
            selected_voice = voices[0]
        
        if selected_voice:
            engine.setProperty('voice', selected_voice.id)
            print(f"Selected voice: {selected_voice.name}")
        
        # Set slower speech rate for more natural delivery (default is usually 200)
        engine.setProperty('rate', 120)  # Slower rate for clearer speech
        
        # Set volume to comfortable level
        engine.setProperty('volume', 0.85)  # Slightly lower volume
        
        print("TTS engine initialized with improved voice settings.")
    return engine

def _save_to_bytes_sync(tts_engine, text: str) -> bytes:
    """Synchronous helper function to save TTS to bytes."""
    with io.BytesIO() as bio:
        # pyttsx3's save_to_file can't directly write to BytesIO.
        # A common workaround is to save to a temporary file, read it, then delete.
        # Or, if the engine supports it, get audio data directly (pyttsx3 doesn't easily do this for bytes).
        # Let's use a temporary file approach for pyttsx3 as it's more straightforward with its API.
        # This is not ideal for performance due to disk I/O.
        # Consider gTTS or other libraries if direct byte output is critical and pyttsx3 is too slow.
        
        import tempfile
        import os
        temp_file_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio_file:
                temp_file_path = tmp_audio_file.name
            
            tts_engine.save_to_file(text, temp_file_path)
            tts_engine.runAndWait()
            
            with open(temp_file_path, 'rb') as f_wav:
                audio_bytes = f_wav.read()
            return audio_bytes
        finally:
            if temp_file_path and os.path.exists(temp_file_path):
                os.remove(temp_file_path)

async def text_to_speech_bytes(text: str) -> bytes:
    """
    Converts text to speech and returns the audio data as bytes.
    Uses a thread pool to avoid blocking the event loop.
    """
    tts_engine = initialize_tts_engine()
    if not tts_engine:
        raise Exception("TTS engine could not be initialized.")

    try:
        print(f"Synthesizing speech for text: '{text}'")
        # Run the blocking pyttsx3 operations in a separate thread
        audio_bytes = await run_in_threadpool(_save_to_bytes_sync, tts_engine, text)
        # For Python 3.9+ you could use:
        # audio_bytes = await asyncio.to_thread(_save_to_bytes_sync, tts_engine, text)
        print(f"Speech synthesized, returning {len(audio_bytes)} bytes.")
        return audio_bytes
    except Exception as e:
        print(f"Error during text-to-speech conversion to bytes: {e}")
        raise

# Keep the old function for compatibility or other use cases if needed, or remove it.
async def text_to_speech_file(text: str) -> str:
    """
    Converts text to speech and saves it as a temporary WAV file.
    Returns the path to the temporary WAV file.
    The caller is responsible for deleting the file after use.
    """
    tts_engine = initialize_tts_engine()
    if not tts_engine:
        raise Exception("TTS engine could not be initialized.")

    temp_file_path = "" # Initialize to prevent reference before assignment in finally if error occurs early
    try:
        # Create a temporary file to save the speech output
        # Suffix is important for FastAPI's FileResponse to correctly set MIME type
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio_file:
            temp_file_path = tmp_audio_file.name
        
        print(f"Synthesizing speech for text: '{text}' to {temp_file_path}")
        tts_engine.save_to_file(text, temp_file_path)
        tts_engine.runAndWait() # Blocks until speaking/saving is complete
        print(f"Speech saved to {temp_file_path}")
        return temp_file_path
    except Exception as e:
        print(f"Error during text-to-speech conversion: {e}")
        # Clean up temp file if created and an error occurs before returning
        if 'temp_file_path' in locals() and os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        raise

# Example usage (for testing this module directly):
# if __name__ == "__main__":
#     import asyncio
#     async def main_test():
#         sample_text = "Hello, this is a test of the text to speech system."
#         try:
#             file_path = await text_to_speech_file(sample_text)
#             print(f"Test audio saved to: {file_path}")
#             # Here you would typically play the file or send it somewhere
#             # For testing, we'll just print the path and assume it worked.
#             # os.remove(file_path) # Clean up if you're done with it
#         except Exception as e:
#             print(f"Test failed: {e}")
#     asyncio.run(main_test())