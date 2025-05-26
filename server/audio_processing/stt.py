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

async def transcribe_audio_file(input_audio_file_path: str) -> str:
    """
    Transcribes an audio file (e.g., webm, wav, mp3) using Whisper.
    The input is expected to be a path to an audio file.
    """
    loaded_model = load_model()
    if not loaded_model:
        raise Exception("Whisper model could not be loaded.")

    # Temporary file paths for conversion if needed
    webm_file_path_internal = None # If input is already webm
    wav_file_path_internal = None  # Path for WAV file Whisper will use

    try:
        # Determine the input file type and prepare a WAV file for Whisper
        # pydub can handle various input formats and convert to WAV
        
        # Create a temporary WAV file path
        # Suffix from original file might not be '.wav', so we create a new temp .wav file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav_file_for_whisper:
            wav_file_path_internal = tmp_wav_file_for_whisper.name

        print(f"Attempting to convert {input_audio_file_path} to WAV at {wav_file_path_internal}")
        try:
            audio_segment = AudioSegment.from_file(input_audio_file_path) # pydub auto-detects format
            audio_segment.export(wav_file_path_internal, format="wav")
            print(f"Successfully converted {input_audio_file_path} to {wav_file_path_internal}")
        except Exception as e_conv:
            print(f"Error converting audio with pydub from {input_audio_file_path}: {e_conv}")
            raise

        print(f"Transcribing audio file: {wav_file_path_internal}")
        result = loaded_model.transcribe(wav_file_path_internal, fp16=False) # fp16=False if not using GPU or issues
        transcribed_text = result["text"]
        print(f"Transcription result: {transcribed_text}")

        return transcribed_text

    except Exception as e:
        print(f"Error during transcription: {e}")
        raise
    finally:
        # Clean up the temporary WAV file created for Whisper
        if wav_file_path_internal and os.path.exists(wav_file_path_internal):
            try:
                os.remove(wav_file_path_internal)
                print(f"Cleaned up temporary WAV file: {wav_file_path_internal}")
            except Exception as e_clean_wav:
                print(f"Error cleaning up temp WAV file {wav_file_path_internal}: {e_clean_wav}")
        
        # The original input_audio_file_path (which was a temp file from main.py) 
        # is cleaned up in main.py's finally block.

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