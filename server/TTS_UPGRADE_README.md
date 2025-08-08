# Enhanced Text-to-Speech (TTS) System

The Call Assistant now supports multiple high-quality TTS providers for more realistic and human-like speech synthesis.

## 🎯 What's New

### Multi-Provider Support
- **Azure Cognitive Services**: Premium neural voices with natural intonation
- **Google Cloud Text-to-Speech**: WaveNet and Journey voices for lifelike speech
- **ElevenLabs**: AI-powered voices with emotional expression and personality
- **pyttsx3**: Local fallback engine (always available)

### Key Features
- **Automatic Fallback**: If a premium provider fails, the system automatically falls back to pyttsx3
- **Flexible Configuration**: Configure via JSON file or environment variables
- **Async Support**: Both synchronous and asynchronous APIs available
- **Voice Variety**: Access to dozens of high-quality voices across providers

## 🚀 Quick Start

### 1. Install Dependencies (Optional)

For enhanced TTS providers, install additional dependencies:

```bash
pip install -r tts_requirements.txt
```

### 2. Basic Usage (No Setup Required)

The system works out-of-the-box with pyttsx3:

```python
from audio_processing.tts import text_to_speech_bytes, text_to_speech_file

# Generate audio bytes
audio_data = text_to_speech_bytes("Hello, world!")

# Save to file
success = text_to_speech_file("Hello, world!", "output.wav")
```

### 3. Configure Premium Providers

Edit `server/tts_config.json` to use premium providers:

```json
{
  "provider": "azure",
  "azure_key": "your_azure_key",
  "azure_region": "eastus",
  "azure_voice": "en-US-AriaNeural",
  "fallback_to_pyttsx3": true
}
```

## 🔧 Configuration Options

### Provider Selection

Set your preferred provider in `tts_config.json` or via environment variable:

```bash
# Environment variable
set TTS_PROVIDER=azure
# or
set TTS_PROVIDER=google
# or
set TTS_PROVIDER=elevenlabs
# or
set TTS_PROVIDER=pyttsx3
```

### Azure Cognitive Services

**Setup:**
1. Create an Azure Speech resource
2. Get your subscription key and region
3. Configure:

```json
{
  "provider": "azure",
  "azure_key": "your_subscription_key",
  "azure_region": "eastus",
  "azure_voice": "en-US-AriaNeural"
}
```

**Environment Variables:**
```bash
set AZURE_SPEECH_KEY=your_key
set AZURE_SPEECH_REGION=eastus
set AZURE_VOICE=en-US-AriaNeural
```

**Popular Voices:**
- `en-US-AriaNeural` - Warm, confident female voice
- `en-US-JennyNeural` - Friendly, conversational female voice
- `en-US-GuyNeural` - Professional male voice
- `en-US-AmberNeural` - Energetic female voice

### Google Cloud Text-to-Speech

**Setup:**
1. Create a Google Cloud project
2. Enable the Text-to-Speech API
3. Create a service account and download JSON credentials
4. Configure:

```json
{
  "provider": "google",
  "google_credentials_path": "/path/to/service-account.json",
  "google_voice": "en-US-Journey-F"
}
```

**Environment Variables:**
```bash
set GOOGLE_APPLICATION_CREDENTIALS=C:\path\to\service-account.json
set GOOGLE_VOICE=en-US-Journey-F
```

**Popular Voices:**
- `en-US-Journey-F` - Natural, expressive female voice
- `en-US-Journey-D` - Conversational, warm voice
- `en-US-Journey-O` - Optimistic, friendly voice
- `en-US-Wavenet-A` - High-quality WaveNet female voice

### ElevenLabs

**Setup:**
1. Sign up at [ElevenLabs](https://elevenlabs.io/)
2. Get your API key from the dashboard
3. Configure:

```json
{
  "provider": "elevenlabs",
  "elevenlabs_api_key": "your_api_key",
  "elevenlabs_voice_id": "21m00Tcm4TlvDq8ikWAM"
}
```

**Environment Variables:**
```bash
set ELEVENLABS_API_KEY=your_api_key
set ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM
```

**Popular Voices:**
- `21m00Tcm4TlvDq8ikWAM` - Rachel (calm, confident)
- `EXAVITQu4vr4xnSDxMaL` - Bella (soft, pleasant)
- `ErXwobaYiN019PkySvjV` - Antoni (well-rounded)
- `pNInz6obpgDQGcFmaJgB` - Adam (deep, authoritative)

## 📝 API Reference

### Synchronous Functions

```python
def text_to_speech_bytes(text: str) -> bytes:
    """Convert text to speech and return audio bytes"""

def text_to_speech_file(text: str, filename: str) -> bool:
    """Convert text to speech and save to file"""
```

### Asynchronous Functions

```python
async def text_to_speech_bytes_async(text: str) -> bytes:
    """Convert text to speech and return audio bytes (async)"""

async def text_to_speech_file_async(text: str) -> str:
    """Convert text to speech and return temp file path (async)"""
```

### Configuration Functions

```python
def load_tts_config() -> TTSConfig:
    """Load TTS configuration from file or environment"""

def initialize_tts_engine():
    """Initialize TTS engine based on configuration"""
```

## 🧪 Testing

Run the test script to verify your setup:

```bash
python test_enhanced_tts.py
```

This will:
- Check which providers are available
- Test the current configuration
- Generate sample audio
- Provide setup instructions

## 🔍 Troubleshooting

### Common Issues

**"Provider not available" errors:**
- Install the required dependencies: `pip install -r tts_requirements.txt`
- Check your API credentials
- Verify network connectivity

**Audio quality issues:**
- Try different voices within your provider
- Check your internet connection for cloud providers
- Consider switching to a different provider

**Performance issues:**
- Cloud providers may have latency; consider caching
- pyttsx3 is fastest but lower quality
- ElevenLabs has the best quality but may be slower

### Fallback Behavior

The system automatically falls back to pyttsx3 if:
- The configured provider is unavailable
- API credentials are missing or invalid
- Network connectivity issues occur
- `fallback_to_pyttsx3` is set to `true` (default)

## 💡 Best Practices

1. **Start with pyttsx3** for development and testing
2. **Use Azure or Google** for production applications
3. **Try ElevenLabs** for the most human-like voices
4. **Enable fallback** to ensure reliability
5. **Cache audio** for frequently used phrases
6. **Test different voices** to find the best fit for your use case

## 📊 Provider Comparison

| Provider | Quality | Speed | Cost | Setup Complexity |
|----------|---------|-------|------|------------------|
| pyttsx3 | ⭐⭐ | ⭐⭐⭐⭐⭐ | Free | ⭐ |
| Azure | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | $ | ⭐⭐ |
| Google | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | $ | ⭐⭐⭐ |
| ElevenLabs | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | $$ | ⭐⭐ |

## 🔗 Resources

- [Azure Speech Service Documentation](https://docs.microsoft.com/en-us/azure/cognitive-services/speech-service/)
- [Google Cloud Text-to-Speech Documentation](https://cloud.google.com/text-to-speech/docs)
- [ElevenLabs API Documentation](https://docs.elevenlabs.io/)
- [pyttsx3 Documentation](https://pyttsx3.readthedocs.io/)

---

**Note:** The enhanced TTS system maintains backward compatibility. Existing code will continue to work without any changes, using pyttsx3 as the default provider.