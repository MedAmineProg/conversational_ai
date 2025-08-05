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
import librosa # For audio resampling

# Load the Whisper model - upgraded to medium for better accuracy
MODEL_SIZE = "medium"  # Better accuracy than small, still reasonable speed on GPU
model = None

# Audio parameters expected by Whisper (typically)
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2 # Bytes per sample (16-bit PCM)

def load_model():
    global model
    if model is None:
        import torch
        
        # Determine device (GPU if available, otherwise CPU)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device_name = "GPU (CUDA)" if device == "cuda" else "CPU"
        
        print(f"Loading Whisper model: {MODEL_SIZE} on {device_name}...")
        model = whisper.load_model(MODEL_SIZE, device=device)
        print(f"Whisper model loaded on {device_name}.")
    return model

async def transcribe_audio_bytes(audio_bytes: bytes) -> str:
    """
    Transcribes audio data provided as bytes using Whisper.
    Enhanced with better audio validation, format detection, and error handling.
    """
    loaded_model = load_model()
    if not loaded_model:
        raise Exception("Whisper model could not be loaded.")

    # Validate input
    if not audio_bytes or len(audio_bytes) < 1000:  # Minimum reasonable audio size
        print(f"Audio too short: {len(audio_bytes)} bytes")
        return ""
    
    print(f"Processing audio: {len(audio_bytes)} bytes")
    
    try:
        audio_segment = None
        
        # Method 1: Try to detect and load as a complete audio file (WebM, MP3, WAV, etc.)
        try:
            audio_io = io.BytesIO(audio_bytes)
            audio_segment = AudioSegment.from_file(audio_io)
            print(f"Successfully loaded as audio file: {audio_segment.frame_rate}Hz, {audio_segment.channels}ch, {len(audio_segment)}ms")
        except Exception as e1:
            print(f"Failed to load as audio file: {e1}")
            
            # Method 2: Try as raw PCM with different configurations
            for sample_width in [2, 1, 4]:  # 16-bit, 8-bit, 32-bit
                for channels in [1, 2]:  # mono, stereo
                    for frame_rate in [16000, 44100, 48000, 8000]:  # Common sample rates
                        if len(audio_bytes) % (sample_width * channels) == 0:
                            try:
                                audio_segment = AudioSegment(
                                    data=audio_bytes, 
                                    sample_width=sample_width, 
                                    frame_rate=frame_rate, 
                                    channels=channels
                                )
                                print(f"Successfully loaded as raw PCM: {frame_rate}Hz, {channels}ch, {sample_width}B/sample")
                                break
                            except Exception:
                                continue
                    if audio_segment:
                        break
                if audio_segment:
                    break
            
            if not audio_segment:
                print("Failed to load audio in any format")
                return ""
        
        # Validate audio segment
        if len(audio_segment) < 100:  # Less than 100ms
            print(f"Audio too short after loading: {len(audio_segment)}ms")
            return ""
        
        # Convert to mono if stereo
        if audio_segment.channels > 1:
            audio_segment = audio_segment.set_channels(1)
            print("Converted to mono")
        
        # Normalize and enhance audio
        original_dbfs = audio_segment.dBFS
        audio_segment = audio_segment.normalize()
        
        # Apply intelligent gain based on audio level
        if original_dbfs < -20:  # Very quiet audio
            audio_segment = audio_segment + 15  # Significant boost
            print(f"Applied 15dB boost to quiet audio (was {original_dbfs:.1f}dBFS)")
        elif original_dbfs < -10:  # Moderately quiet
            audio_segment = audio_segment + 8   # Moderate boost
            print(f"Applied 8dB boost to moderate audio (was {original_dbfs:.1f}dBFS)")
        
        # Apply noise reduction by removing very quiet parts
        # This helps with background noise and silence
        if audio_segment.dBFS < -30:
            print("Audio appears to be mostly silence or noise")
            return ""
        
        # Convert to numpy array for Whisper
        with io.BytesIO() as wav_io:
            # Export as WAV with optimal settings for speech
            audio_segment.export(
                wav_io, 
                format="wav",
                parameters=["-ac", "1", "-ar", str(SAMPLE_RATE)]  # Force mono and sample rate
            )
            wav_io.seek(0)
            
            try:
                audio_np, samplerate = sf.read(wav_io, dtype='float32')
            except Exception as e:
                print(f"Failed to read WAV data: {e}")
                return ""
        
        # Validate numpy array
        if len(audio_np) == 0:
            print("Empty audio array after conversion")
            return ""
        
        # Resample if necessary
        if samplerate != SAMPLE_RATE:
            print(f"Resampling from {samplerate}Hz to {SAMPLE_RATE}Hz")
            audio_np = librosa.resample(audio_np, orig_sr=samplerate, target_sr=SAMPLE_RATE)
        
        duration = len(audio_np) / SAMPLE_RATE
        print(f"Final audio: {duration:.2f}s, RMS: {np.sqrt(np.mean(audio_np**2)):.4f}")
        
        # Skip transcription if audio is too short or too quiet
        if duration < 0.1:  # Less than 100ms
            print("Audio too short for transcription")
            return ""
        
        rms_level = np.sqrt(np.mean(audio_np**2))
        if rms_level < 0.001:  # Very quiet audio
            print(f"Audio too quiet for transcription (RMS: {rms_level:.6f})")
            return ""
        
        # Transcribe with optimized settings for medium model
        loop = asyncio.get_event_loop()
        transcribe_func = functools.partial(
            loaded_model.transcribe, 
            audio_np,
            fp16=False,
            language="en",
            task="transcribe",
            temperature=0.0,  # Deterministic
            best_of=2,  # Better accuracy with medium model
            beam_size=5,  # Increased for better accuracy
            patience=1.0,
            suppress_tokens="-1",
            initial_prompt="Professional phone conversation transcription. Clear speech.",
            condition_on_previous_text=False,
            no_speech_threshold=0.15,  # More sensitive for medium model
            logprob_threshold=-0.7,  # More sensitive
            compression_ratio_threshold=2.4,  # Adjusted for medium model
            word_timestamps=False
        )
        
        result = await loop.run_in_executor(None, transcribe_func)
        transcribed_text = result["text"].strip()
        
        # Validate transcription result
        if not transcribed_text:
            print("Empty transcription result")
            return ""
        
        # Filter out common false positives
        false_positives = [
            "phone ringing", "ringing", "beep", "beeping", "dial tone", 
            "busy signal", "static", "noise", "silence", "...", ".",
            "thank you", "thanks", "mm-hmm", "uh-huh", "yeah", "yes", "no",
            "hello", "hi", "hey"
        ]
        
        text_lower = transcribed_text.lower().strip()
        if len(text_lower) < 3 or text_lower in false_positives:
            print(f"Filtered out likely false positive: '{transcribed_text}'")
            return ""
        
        # Check for repetitive or nonsensical output
        words = text_lower.split()
        if len(words) > 1 and len(set(words)) == 1:  # All words are the same
            print(f"Filtered out repetitive transcription: '{transcribed_text}'")
            return ""
        
        print(f"Valid transcription: '{transcribed_text}'")
        return transcribed_text

    except Exception as e:
        print(f"Error during transcription: {e}")
        import traceback
        traceback.print_exc()
        return ""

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