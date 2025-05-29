import whisper
import numpy as np
import io
import soundfile as sf # For reading audio bytes
from fastapi import UploadFile # Though we'll receive bytes directly in WebSocket
import os
import tempfile
from pydub import AudioSegment
import asyncio
import functools # Add this import

# Load the Whisper model
MODEL_SIZE = "base"
model = None

# Audio parameters expected by Whisper (typically)
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2 # Bytes per sample (16-bit PCM)

def load_model():
    global model
    if model is None:
        print(f"Loading Whisper model: {MODEL_SIZE}...")
        model = whisper.load_model(MODEL_SIZE)
        print("Whisper model loaded.")
    return model

async def transcribe_audio_bytes(audio_bytes: bytes) -> str:
    """
    Transcribes audio data provided as bytes using Whisper.
    Assumes audio_bytes are in a format directly processable or easily convertible.
    For this example, we'll assume it's raw PCM that needs to be formed into a WAV-like structure
    or directly converted to the float32 numpy array Whisper expects.
    """
    loaded_model = load_model()
    if not loaded_model:
        raise Exception("Whisper model could not be loaded.")

    transcribed_text = ""
    try:
        # Whisper expects a float32 numpy array. 
        # The audio_bytes from WebSocket will likely be raw PCM (e.g., 16-bit integers).
        # We need to convert these bytes to the format Whisper expects.
        
        # Method 1: Save to a temporary WAV file in memory and reload (simpler to implement initially)
        # This adds some I/O overhead but leverages existing audio libraries well.
        audio_segment = AudioSegment(data=audio_bytes, sample_width=SAMPLE_WIDTH, frame_rate=SAMPLE_RATE, channels=CHANNELS)
        
        # Create a temporary in-memory file for Whisper processing
        with io.BytesIO() as wav_io:
            audio_segment.export(wav_io, format="wav")
            wav_io.seek(0) # Rewind to the beginning of the BytesIO object
            
            # Use soundfile to read the WAV data from BytesIO into a NumPy array
            # This is more direct than writing to a disk tempfile for Whisper's transcribe method
            # if it can take a file-like object or path.
            # Whisper's transcribe method takes a file path or a NumPy array.
            # Let's convert to NumPy array directly.
            audio_np, samplerate = sf.read(wav_io, dtype='float32')

        if samplerate != SAMPLE_RATE:
            # Resample if necessary, though client should send at correct rate
            # This is a more complex step, ideally client sends correct format
            print(f"Warning: Audio sample rate {samplerate} differs from expected {SAMPLE_RATE}. Resampling not implemented here.")
            # For simplicity, we'll proceed, but this could affect accuracy.

        print(f"Transcribing audio chunk of length: {len(audio_np)/samplerate:.2f}s")
        # Run transcription in a thread pool executor as it's CPU-bound
        loop = asyncio.get_event_loop()
        # Use functools.partial to correctly pass keyword arguments
        transcribe_func = functools.partial(loaded_model.transcribe, audio_np, fp16=False)
        result = await loop.run_in_executor(None, transcribe_func)
        transcribed_text = result["text"]
        print(f"Transcription chunk result: {transcribed_text}")

        return transcribed_text.strip()

    except Exception as e:
        print(f"Error during streaming transcription: {e}")
        # Depending on the error, you might want to return empty string or re-raise
        return "" # Return empty on error to avoid breaking flow

# Keep the old function for compatibility or other use cases if needed, or remove it.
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
            # Ensure it's mono and correct sample rate for Whisper if possible with pydub
            audio_segment = audio_segment.set_channels(CHANNELS)
            audio_segment = audio_segment.set_frame_rate(SAMPLE_RATE)
            audio_segment.export(wav_file_path_internal, format="wav")
            print(f"Successfully converted {input_audio_file_path} to {wav_file_path_internal}")
        except Exception as e_conv:
            print(f"Error converting audio with pydub from {input_audio_file_path}: {e_conv}")
            raise

        print(f"Transcribing audio file: {wav_file_path_internal}")
        # Run transcription in a thread pool executor
        loop = asyncio.get_event_loop()
        # Use functools.partial to correctly pass keyword arguments
        transcribe_func = functools.partial(loaded_model.transcribe, wav_file_path_internal, fp16=False)
        result = await loop.run_in_executor(None, transcribe_func)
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