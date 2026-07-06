import pyttsx3
import io
import asyncio
from fastapi.concurrency import run_in_threadpool
import tempfile
import os
import json
import logging
from typing import Optional, Dict, Any
from enum import Enum
from dataclasses import dataclass

# Import audio cache
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.audio_cache import get_cached_audio, cache_audio

# Advanced TTS providers
try:
    import azure.cognitiveservices.speech as speechsdk
    AZURE_AVAILABLE = True
except ImportError:
    AZURE_AVAILABLE = False

try:
    from google.cloud import texttospeech
    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False

try:
    import elevenlabs
    ELEVENLABS_AVAILABLE = True
except ImportError:
    ELEVENLABS_AVAILABLE = False

logger = logging.getLogger(__name__)

class TTSProvider(Enum):
    """Available TTS providers"""
    AZURE = "azure"
    GOOGLE = "google"
    ELEVENLABS = "elevenlabs"
    PYTTSX3 = "pyttsx3"  # Fallback

@dataclass
class TTSConfig:
    """TTS configuration"""
    provider: TTSProvider = TTSProvider.PYTTSX3
    azure_key: Optional[str] = None
    azure_region: Optional[str] = None
    azure_voice: str = "en-US-AriaNeural"  # High-quality neural voice
    google_credentials_path: Optional[str] = None
    google_voice: str = "en-US-Journey-F"  # Natural sounding voice
    elevenlabs_api_key: Optional[str] = None
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"  # Rachel voice
    fallback_to_pyttsx3: bool = True

engine = None
tts_config = None

def load_tts_config() -> TTSConfig:
    """Load TTS configuration from environment variables or config file"""
    global tts_config
    if tts_config is None:
        # Try to load from config file first
        config_path = os.path.join(os.path.dirname(__file__), '..', 'tts_config.json')
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
                    tts_config = TTSConfig(
                        provider=TTSProvider(config_data.get('provider', 'pyttsx3')),
                        azure_key=config_data.get('azure_key'),
                        azure_region=config_data.get('azure_region'),
                        azure_voice=config_data.get('azure_voice', 'en-US-AriaNeural'),
                        google_credentials_path=config_data.get('google_credentials_path'),
                        google_voice=config_data.get('google_voice', 'en-US-Journey-F'),
                        elevenlabs_api_key=config_data.get('elevenlabs_api_key'),
                        elevenlabs_voice_id=config_data.get('elevenlabs_voice_id', '21m00Tcm4TlvDq8ikWAM'),
                        fallback_to_pyttsx3=config_data.get('fallback_to_pyttsx3', True)
                    )
            except Exception as e:
                logger.warning(f"Failed to load TTS config from file: {e}")
                tts_config = TTSConfig()
        else:
            # Load from environment variables
            provider_str = os.getenv('TTS_PROVIDER', 'pyttsx3').lower()
            try:
                provider = TTSProvider(provider_str)
            except ValueError:
                logger.warning(f"Invalid TTS provider '{provider_str}', using pyttsx3")
                provider = TTSProvider.PYTTSX3
            
            tts_config = TTSConfig(
                provider=provider,
                azure_key=os.getenv('AZURE_SPEECH_KEY'),
                azure_region=os.getenv('AZURE_SPEECH_REGION', 'eastus'),
                azure_voice=os.getenv('AZURE_VOICE', 'en-US-AriaNeural'),
                google_credentials_path=os.getenv('GOOGLE_APPLICATION_CREDENTIALS'),
                google_voice=os.getenv('GOOGLE_VOICE', 'en-US-Journey-F'),
                elevenlabs_api_key=os.getenv('ELEVENLABS_API_KEY'),
                elevenlabs_voice_id=os.getenv('ELEVENLABS_VOICE_ID', '21m00Tcm4TlvDq8ikWAM'),
                fallback_to_pyttsx3=os.getenv('TTS_FALLBACK', 'true').lower() == 'true'
            )
    
    return tts_config

def initialize_tts_engine():
    """Initialize TTS engine based on configuration"""
    global engine
    if engine is None:
        config = load_tts_config()
        logger.info(f"Initializing TTS with provider: {config.provider.value}")
        
        # Try to initialize the configured provider
        if config.provider == TTSProvider.AZURE and AZURE_AVAILABLE and config.azure_key:
            try:
                engine = AzureTTSEngine(config)
                logger.info("Azure TTS engine initialized successfully")
                return engine
            except Exception as e:
                logger.error(f"Failed to initialize Azure TTS: {e}")
        
        elif config.provider == TTSProvider.GOOGLE and GOOGLE_AVAILABLE and config.google_credentials_path:
            try:
                engine = GoogleTTSEngine(config)
                logger.info("Google TTS engine initialized successfully")
                return engine
            except Exception as e:
                logger.error(f"Failed to initialize Google TTS: {e}")
        
        elif config.provider == TTSProvider.ELEVENLABS and ELEVENLABS_AVAILABLE and config.elevenlabs_api_key:
            try:
                engine = ElevenLabsTTSEngine(config)
                logger.info("ElevenLabs TTS engine initialized successfully")
                return engine
            except Exception as e:
                logger.error(f"Failed to initialize ElevenLabs TTS: {e}")
        
        # Fallback to pyttsx3 or if explicitly requested
        if config.fallback_to_pyttsx3 or config.provider == TTSProvider.PYTTSX3:
            try:
                engine = PyTTSX3Engine(config)
                logger.info("pyttsx3 TTS engine initialized as fallback")
                return engine
            except Exception as e:
                logger.error(f"Failed to initialize pyttsx3 TTS: {e}")
                raise
        
        raise Exception("No TTS engine could be initialized")
    
    return engine


class BaseTTSEngine:
    """Base class for TTS engines"""
    def __init__(self, config: TTSConfig):
        self.config = config
    
    def text_to_speech_bytes(self, text: str) -> bytes:
        """Convert text to speech and return audio bytes"""
        raise NotImplementedError
    
    def text_to_speech_file(self, text: str, filename: str) -> bool:
        """Convert text to speech and save to file"""
        try:
            audio_bytes = self.text_to_speech_bytes(text)
            with open(filename, 'wb') as f:
                f.write(audio_bytes)
            return True
        except Exception as e:
            logger.error(f"Error saving TTS to file: {e}")
            return False


class PyTTSX3Engine(BaseTTSEngine):
    """pyttsx3 TTS engine implementation.

    pyttsx3's SAPI5 driver on Windows reliably hangs on the second
    save_to_file()/runAndWait() call against the same engine instance within
    one process (a long-standing upstream issue). We pick the voice once at
    startup, then spin up a fresh engine per synthesis call — pyttsx3.init()
    is cheap, and this is the documented workaround.
    """
    def __init__(self, config: TTSConfig):
        super().__init__(config)
        self.voice_id = self._select_voice_id()

    def _select_voice_id(self) -> Optional[str]:
        """Pick a voice once; reused to configure each per-call engine."""
        probe_engine = pyttsx3.init()
        try:
            voices = probe_engine.getProperty('voices')

            selected_voice = None
            for voice in voices:
                if 'female' in voice.name.lower() or 'zira' in voice.name.lower() or 'hazel' in voice.name.lower():
                    selected_voice = voice
                    break

            if selected_voice is None and voices:
                selected_voice = voices[0]

            if selected_voice:
                logger.info(f"Selected voice: {selected_voice.name}")
                return selected_voice.id
            return None
        finally:
            probe_engine.stop()

    def text_to_speech_bytes(self, text: str) -> bytes:
        """Convert text to speech using a fresh pyttsx3 engine per call."""
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_filename = temp_file.name

        engine = pyttsx3.init()
        try:
            if self.voice_id:
                engine.setProperty('voice', self.voice_id)
            engine.setProperty('rate', 180)
            engine.setProperty('volume', 0.85)

            engine.save_to_file(text, temp_filename)
            engine.runAndWait()

            with open(temp_filename, 'rb') as f:
                audio_bytes = f.read()

            return audio_bytes
        finally:
            engine.stop()
            if os.path.exists(temp_filename):
                os.unlink(temp_filename)


class AzureTTSEngine(BaseTTSEngine):
    """Azure Cognitive Services TTS engine"""
    def __init__(self, config: TTSConfig):
        super().__init__(config)
        if not AZURE_AVAILABLE:
            raise ImportError("Azure Speech SDK not available")
        
        import azure.cognitiveservices.speech as speechsdk
        
        speech_config = speechsdk.SpeechConfig(
            subscription=config.azure_key,
            region=config.azure_region
        )
        speech_config.speech_synthesis_voice_name = config.azure_voice
        speech_config.set_speech_synthesis_output_format(
            speechsdk.SpeechSynthesisOutputFormat.Audio16Khz32KBitRateMonoPcm
        )
        
        self.synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=speech_config,
            audio_config=None
        )
    
    def text_to_speech_bytes(self, text: str) -> bytes:
        """Convert text to speech using Azure TTS"""
        result = self.synthesizer.speak_text_async(text).get()
        
        if result.reason == result.reason.SynthesizingAudioCompleted:
            return result.audio_data
        else:
            error_msg = f"Azure TTS failed: {result.reason}"
            if result.cancellation_details:
                error_msg += f" - {result.cancellation_details.reason}"
            raise Exception(error_msg)


class GoogleTTSEngine(BaseTTSEngine):
    """Google Cloud Text-to-Speech engine"""
    def __init__(self, config: TTSConfig):
        super().__init__(config)
        if not GOOGLE_AVAILABLE:
            raise ImportError("Google Cloud TTS not available")
        
        from google.cloud import texttospeech
        
        self.client = texttospeech.TextToSpeechClient()
        self.voice = texttospeech.VoiceSelectionParams(
            language_code="en-US",
            name=config.google_voice
        )
        self.audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000
        )
    
    def text_to_speech_bytes(self, text: str) -> bytes:
        """Convert text to speech using Google Cloud TTS"""
        from google.cloud import texttospeech
        
        synthesis_input = texttospeech.SynthesisInput(text=text)
        
        response = self.client.synthesize_speech(
            input=synthesis_input,
            voice=self.voice,
            audio_config=self.audio_config
        )
        
        return response.audio_content


class ElevenLabsTTSEngine(BaseTTSEngine):
    """ElevenLabs TTS engine"""
    def __init__(self, config: TTSConfig):
        super().__init__(config)
        if not ELEVENLABS_AVAILABLE:
            raise ImportError("ElevenLabs not available")
        
        from elevenlabs.client import ElevenLabs
        self.client = ElevenLabs(api_key=config.elevenlabs_api_key)
        self.voice_id = config.elevenlabs_voice_id
    
    def text_to_speech_bytes(self, text: str) -> bytes:
        """Convert text to speech using ElevenLabs"""
        try:
            audio = self.client.text_to_speech.convert(
                text=text,
                voice_id=self.voice_id,
                model_id="eleven_monolingual_v1"
            )
            
            # Convert generator to bytes
            audio_bytes = b''.join(audio)
            return audio_bytes
        except Exception as e:
            logger.error(f"ElevenLabs TTS error: {e}")
            raise


def text_to_speech_bytes(text: str) -> bytes:
    """Convert text to speech and return audio bytes (synchronous).
    
    Args:
        text (str): The text to convert to speech
        
    Returns:
        bytes: The audio data as bytes
    """
    try:
        tts_engine = initialize_tts_engine()
        return tts_engine.text_to_speech_bytes(text)
    except Exception as e:
        logger.error(f"Error in text_to_speech_bytes: {e}")
        return b''  # Return empty bytes on error


def text_to_speech_file(text: str, filename: str) -> bool:
    """Convert text to speech and save to a file (synchronous).
    
    Args:
        text (str): The text to convert to speech
        filename (str): The output filename
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        tts_engine = initialize_tts_engine()
        return tts_engine.text_to_speech_file(text, filename)
    except Exception as e:
        logger.error(f"Error in text_to_speech_file: {e}")
        return False


async def text_to_speech_bytes_async(text: str) -> bytes:
    """
    Converts text to speech and returns the audio data as bytes.
    Uses the configured TTS engine to convert text to speech.
    Includes audio caching for improved performance.
    """
    # Get current TTS provider for cache key
    config = load_tts_config()
    provider = config.provider.value
    
    # Check cache first
    cached_audio = get_cached_audio(text, provider)
    if cached_audio:
        logger.info(f"Audio cache hit for text: '{text[:50]}...' (provider: {provider})")
        return cached_audio
    
    # Cache miss - generate audio
    tts_engine = initialize_tts_engine()
    if not tts_engine:
        raise Exception("TTS engine could not be initialized.")

    try:
        logger.info(f"Synthesizing speech for text: '{text}' (provider: {provider})")
        # Use the engine's text_to_speech_bytes method
        audio_bytes = await run_in_threadpool(tts_engine.text_to_speech_bytes, text)
        logger.info(f"Speech synthesized, returning {len(audio_bytes)} bytes.")
        
        # Cache the generated audio
        cache_audio(text, provider, audio_bytes, "wav")
        
        return audio_bytes
    except Exception as e:
        logger.error(f"Error during text-to-speech conversion to bytes: {e}")
        raise

async def text_to_speech_file_async(text: str) -> str:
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
        
        logger.info(f"Synthesizing speech for text: '{text}' to {temp_file_path}")
        # Use the engine's text_to_speech_file method
        success = await run_in_threadpool(tts_engine.text_to_speech_file, text, temp_file_path)
        if not success:
            raise Exception("Failed to generate speech file")
        logger.info(f"Speech saved to {temp_file_path}")
        return temp_file_path
    except Exception as e:
        logger.error(f"Error during text-to-speech conversion: {e}")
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