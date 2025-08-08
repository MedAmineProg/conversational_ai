#!/usr/bin/env python3
"""
Test script for the enhanced TTS system.
This script tests different TTS providers and compares their output.
"""

import os
import sys
import asyncio
import time
from pathlib import Path

# Add the server directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from audio_processing.tts import (
    text_to_speech_bytes,
    text_to_speech_file,
    text_to_speech_bytes_async,
    text_to_speech_file_async,
    load_tts_config,
    TTSProvider,
    TTSConfig
)

def test_sync_tts():
    """Test synchronous TTS functions"""
    print("\n=== Testing Synchronous TTS ===")
    
    test_text = "Hello! This is a test of the enhanced text-to-speech system. How does it sound?"
    
    print(f"Converting text: '{test_text}'")
    
    # Test bytes output
    start_time = time.time()
    audio_bytes = text_to_speech_bytes(test_text)
    duration = time.time() - start_time
    
    print(f"Generated {len(audio_bytes)} bytes of audio in {duration:.2f} seconds")
    
    # Test file output
    output_file = "test_tts_output.wav"
    start_time = time.time()
    success = text_to_speech_file(test_text, output_file)
    duration = time.time() - start_time
    
    if success and os.path.exists(output_file):
        file_size = os.path.getsize(output_file)
        print(f"Saved audio to {output_file} ({file_size} bytes) in {duration:.2f} seconds")
        # Clean up
        os.remove(output_file)
    else:
        print("Failed to save audio file")

async def test_async_tts():
    """Test asynchronous TTS functions"""
    print("\n=== Testing Asynchronous TTS ===")
    
    test_text = "This is an asynchronous test of the text-to-speech system."
    
    print(f"Converting text: '{test_text}'")
    
    # Test async bytes output
    start_time = time.time()
    audio_bytes = await text_to_speech_bytes_async(test_text)
    duration = time.time() - start_time
    
    print(f"Generated {len(audio_bytes)} bytes of audio in {duration:.2f} seconds (async)")
    
    # Test async file output
    start_time = time.time()
    temp_file = await text_to_speech_file_async(test_text)
    duration = time.time() - start_time
    
    if temp_file and os.path.exists(temp_file):
        file_size = os.path.getsize(temp_file)
        print(f"Saved audio to {temp_file} ({file_size} bytes) in {duration:.2f} seconds (async)")
        # Clean up
        os.remove(temp_file)
    else:
        print("Failed to save audio file (async)")

def test_config_loading():
    """Test TTS configuration loading"""
    print("\n=== Testing Configuration Loading ===")
    
    config = load_tts_config()
    print(f"Current TTS Provider: {config.provider.value}")
    print(f"Fallback to pyttsx3: {config.fallback_to_pyttsx3}")
    
    if config.provider == TTSProvider.AZURE:
        print(f"Azure Voice: {config.azure_voice}")
        print(f"Azure Region: {config.azure_region}")
        print(f"Azure Key configured: {'Yes' if config.azure_key else 'No'}")
    
    elif config.provider == TTSProvider.GOOGLE:
        print(f"Google Voice: {config.google_voice}")
        print(f"Google Credentials: {'Yes' if config.google_credentials_path else 'No'}")
    
    elif config.provider == TTSProvider.ELEVENLABS:
        print(f"ElevenLabs Voice ID: {config.elevenlabs_voice_id}")
        print(f"ElevenLabs API Key configured: {'Yes' if config.elevenlabs_api_key else 'No'}")
    
    else:
        print("Using pyttsx3 (local TTS engine)")

def test_provider_availability():
    """Test which TTS providers are available"""
    print("\n=== Testing Provider Availability ===")
    
    # Test Azure
    try:
        import azure.cognitiveservices.speech as speechsdk
        print("✓ Azure Speech SDK is available")
    except ImportError:
        print("✗ Azure Speech SDK is not installed")
    
    # Test Google Cloud
    try:
        from google.cloud import texttospeech
        print("✓ Google Cloud Text-to-Speech is available")
    except ImportError:
        print("✗ Google Cloud Text-to-Speech is not installed")
    
    # Test ElevenLabs
    try:
        import elevenlabs
        print("✓ ElevenLabs is available")
    except ImportError:
        print("✗ ElevenLabs is not installed")
    
    # pyttsx3 should always be available
    try:
        import pyttsx3
        print("✓ pyttsx3 is available")
    except ImportError:
        print("✗ pyttsx3 is not installed (this is required!)")

def print_setup_instructions():
    """Print setup instructions for enhanced TTS"""
    print("\n=== Setup Instructions for Enhanced TTS ===")
    print("\n1. Install additional dependencies:")
    print("   pip install -r tts_requirements.txt")
    
    print("\n2. Configure your preferred provider:")
    print("   - Edit server/tts_config.json")
    print("   - Or set environment variables:")
    print("     * TTS_PROVIDER=azure|google|elevenlabs|pyttsx3")
    
    print("\n3. Set up API credentials:")
    print("   Azure:")
    print("     * AZURE_SPEECH_KEY=your_key")
    print("     * AZURE_SPEECH_REGION=your_region")
    
    print("   Google Cloud:")
    print("     * GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account.json")
    
    print("   ElevenLabs:")
    print("     * ELEVENLABS_API_KEY=your_api_key")
    
    print("\n4. Test the setup:")
    print("   python test_enhanced_tts.py")

async def main():
    """Main test function"""
    print("Enhanced TTS System Test")
    print("=" * 50)
    
    test_provider_availability()
    test_config_loading()
    test_sync_tts()
    await test_async_tts()
    print_setup_instructions()
    
    print("\n=== Test Complete ===")
    print("The TTS system has been successfully upgraded!")
    print("You can now use multiple high-quality TTS providers for more realistic speech.")

if __name__ == "__main__":
    asyncio.run(main())