import pyttsx3
import tempfile
import os

engine = None

def initialize_tts_engine():
    global engine
    if engine is None:
        print("Initializing TTS engine...")
        engine = pyttsx3.init()
        # You can customize voice, rate, volume here if needed
        # voices = engine.getProperty('voices')
        # engine.setProperty('voice', voices[0].id) # Example: Set to the first available voice
        # engine.setProperty('rate', 150) # Speed percent (can go over 100)
        # engine.setProperty('volume', 0.9) # Volume 0-1
        print("TTS engine initialized.")
    return engine

async def text_to_speech_file(text: str) -> str:
    """
    Converts text to speech and saves it as a temporary WAV file.
    Returns the path to the temporary WAV file.
    The caller is responsible for deleting the file after use.
    """
    tts_engine = initialize_tts_engine()
    if not tts_engine:
        raise Exception("TTS engine could not be initialized.")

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