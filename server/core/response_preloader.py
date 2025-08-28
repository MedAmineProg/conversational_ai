#!/usr/bin/env python3
"""
Response Preloader System

This module preloads common responses and their TTS audio to reduce latency
for frequently asked questions and standard greetings.
"""

import asyncio
import logging
import json
from typing import Dict, List, Optional
from pathlib import Path

# Import TTS and caching functions
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audio_processing.tts import text_to_speech_bytes_async
from .audio_cache import cache_audio
from .response_cache import get_cached_response, cache_response

logger = logging.getLogger(__name__)

class ResponsePreloader:
    """Preloads common responses and their audio for faster delivery"""
    
    def __init__(self):
        self.common_responses = {
            # Greetings and basic interactions
            "greeting": [
                "Hello! How can I help you today?",
                "Good morning! What can I assist you with?",
                "Hi there! How may I help you?",
                "Welcome! What would you like to know?"
            ],
            
            # Appointment related
            "appointment_confirmation": [
                "I'd be happy to help you schedule an appointment.",
                "Let me check our available appointment slots.",
                "I can help you book an appointment with one of our staff members.",
                "What type of appointment would you like to schedule?"
            ],
            
            # Information requests
            "hours_info": [
                "Our office hours are Monday through Friday, 9 AM to 5 PM.",
                "We're open Monday to Friday from 9 AM to 5 PM.",
                "Our business hours are 9 AM to 5 PM, Monday through Friday."
            ],
            
            # Common responses
            "hold_please": [
                "Please hold while I check that information for you.",
                "One moment please, let me look that up.",
                "Please wait while I retrieve that information."
            ],
            
            # Error handling
            "clarification": [
                "I'm sorry, could you please repeat that?",
                "I didn't quite catch that. Could you say it again?",
                "Could you please clarify what you're looking for?"
            ],
            
            # Closing
            "goodbye": [
                "Thank you for calling! Have a great day!",
                "Is there anything else I can help you with today?",
                "Thank you! Please don't hesitate to call if you need anything else."
            ]
        }
        
        self.preloaded_count = 0
        self.failed_preloads = 0
    
    async def preload_common_responses(self, tts_provider: str = "pyttsx3") -> Dict[str, int]:
        """Preload common responses and their TTS audio"""
        logger.info("Starting preload of common responses...")
        
        total_responses = sum(len(responses) for responses in self.common_responses.values())
        processed = 0
        
        for category, responses in self.common_responses.items():
            logger.info(f"Preloading {category} responses ({len(responses)} items)...")
            
            for response_text in responses:
                try:
                    # Preload TTS audio
                    audio_bytes = await text_to_speech_bytes_async(response_text)
                    if audio_bytes:
                        cache_audio(response_text, tts_provider, audio_bytes)
                        self.preloaded_count += 1
                        logger.debug(f"Preloaded audio for: {response_text[:50]}...")
                    else:
                        logger.warning(f"Failed to generate audio for: {response_text[:50]}...")
                        self.failed_preloads += 1
                    
                    processed += 1
                    
                    # Small delay to prevent overwhelming the system
                    await asyncio.sleep(0.1)
                    
                except Exception as e:
                    logger.error(f"Failed to preload response '{response_text[:50]}...': {e}")
                    self.failed_preloads += 1
                    processed += 1
        
        stats = {
            "total_responses": total_responses,
            "successfully_preloaded": self.preloaded_count,
            "failed_preloads": self.failed_preloads,
            "categories": len(self.common_responses)
        }
        
        logger.info(f"Preloading complete: {self.preloaded_count}/{total_responses} responses cached")
        return stats
    
    async def preload_intent_responses(self, intent_responses: Dict[str, List[str]], tts_provider: str = "pyttsx3"):
        """Preload responses for specific intents"""
        logger.info("Preloading intent-specific responses...")
        
        for intent, responses in intent_responses.items():
            logger.debug(f"Preloading responses for intent: {intent}")
            
            for response_text in responses:
                try:
                    # Cache the response text
                    cache_key = f"intent_{intent}_{hash(response_text) % 10000}"
                    cache_response(cache_key, response_text)
                    
                    # Preload TTS audio
                    audio_bytes = await text_to_speech_bytes_async(response_text)
                    if audio_bytes:
                        cache_audio(response_text, tts_provider, audio_bytes)
                        logger.debug(f"Preloaded intent response: {intent} - {response_text[:30]}...")
                    
                    await asyncio.sleep(0.05)  # Smaller delay for intent responses
                    
                except Exception as e:
                    logger.error(f"Failed to preload intent response for {intent}: {e}")
    
    def get_common_response(self, category: str, index: int = 0) -> Optional[str]:
        """Get a preloaded common response by category"""
        if category in self.common_responses:
            responses = self.common_responses[category]
            if 0 <= index < len(responses):
                return responses[index]
        return None
    
    def get_random_response(self, category: str) -> Optional[str]:
        """Get a random response from a category"""
        import random
        if category in self.common_responses:
            responses = self.common_responses[category]
            return random.choice(responses) if responses else None
        return None
    
    def get_preload_stats(self) -> Dict[str, int]:
        """Get preloading statistics"""
        return {
            "preloaded_count": self.preloaded_count,
            "failed_preloads": self.failed_preloads,
            "total_categories": len(self.common_responses),
            "total_responses": sum(len(responses) for responses in self.common_responses.values())
        }

# Global preloader instance
_response_preloader = ResponsePreloader()

async def preload_common_responses(tts_provider: str = "pyttsx3") -> Dict[str, int]:
    """Preload common responses and their TTS audio"""
    return await _response_preloader.preload_common_responses(tts_provider)

async def preload_intent_responses(intent_responses: Dict[str, List[str]], tts_provider: str = "pyttsx3"):
    """Preload responses for specific intents"""
    await _response_preloader.preload_intent_responses(intent_responses, tts_provider)

def get_common_response(category: str, index: int = 0) -> Optional[str]:
    """Get a preloaded common response by category"""
    return _response_preloader.get_common_response(category, index)

def get_random_response(category: str) -> Optional[str]:
    """Get a random response from a category"""
    return _response_preloader.get_random_response(category)

def get_preload_stats() -> Dict[str, int]:
    """Get preloading statistics"""
    return _response_preloader.get_preload_stats()