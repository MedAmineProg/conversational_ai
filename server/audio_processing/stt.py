import whisper
import base64
import tempfile
import os
from pydub import AudioSegment

# Load the Whisper model (e.g., "base", "small", "medium", "large")
# Using "base" for a balance of speed and accuracy for development.
# For higher accuracy, consider "small" or "medium", but they are slower and require more resources.
MODEL_SIZE = "base"
model = None

def load_model():
    global model
    if model is None:
        print(f"Loading Whisper model: {MODEL_SIZE}...")
        model = whisper.load_model(MODEL_SIZE)
        print("Whisper model loaded.")
    return model

async def transcribe_audio_data(base64_audio_data: str) -> str:
    """
    Decodes base64 audio data (expected to be webm or similar),
    converts it to a compatible format if necessary (e.g., WAV),
    and transcribes it using Whisper.
    """
    loaded_model = load_model()
    if not loaded_model:
        raise Exception("Whisper model could not be loaded.")

    try:
        # The base64 string might include a data URI prefix (e.g., "data:audio/webm;base64,")
        if ',' in base64_audio_data:
            header, encoded_data = base64_audio_data.split(',', 1)
        else:
            encoded_data = base64_audio_data
        
        audio_bytes = base64.b64decode(encoded_data)

        # Use a temporary file to save the audio bytes, as Whisper works with file paths.
        # pydub can help ensure it's in a format Whisper likes (e.g., WAV)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp_webm_file:
            tmp_webm_file.write(audio_bytes)
            webm_file_path = tmp_webm_file.name
        
        # Convert webm to wav using pydub, as Whisper handles WAV reliably
        # (Whisper can handle various formats, but explicit conversion can be more robust)
        wav_file_path = webm_file_path.replace(".webm", ".wav")
        try:
            audio_segment = AudioSegment.from_file(webm_file_path) # pydub auto-detects format
            audio_segment.export(wav_file_path, format="wav")
        except Exception as e:
            os.remove(webm_file_path)
            print(f"Error converting audio with pydub: {e}")
            raise

        print(f"Transcribing audio file: {wav_file_path}")
        result = loaded_model.transcribe(wav_file_path, fp16=False) # fp16=False if not using GPU or issues
        transcribed_text = result["text"]
        print(f"Transcription result: {transcribed_text}")

        return transcribed_text

    except Exception as e:
        print(f"Error during transcription: {e}")
        raise
    finally:
        # Clean up temporary files
        if 'webm_file_path' in locals() and os.path.exists(webm_file_path):
            os.remove(webm_file_path)
        if 'wav_file_path' in locals() and os.path.exists(wav_file_path):
            os.remove(wav_file_path)

# Example usage (for testing this module directly):
# if __name__ == "__main__":
#     # This would require a sample base64 encoded audio string
#     # For example, read a small audio file, base64 encode it, and paste here.
#     sample_base64 = "...your_base64_audio_string..."
#     if sample_base64 == "...your_base64_audio_string...":
#         print("Please provide a real base64 audio string for testing.")
#     else:
#         import asyncio
#         text = asyncio.run(transcribe_audio_data(sample_base64))
#         print(f"Test Transcription: {text}")