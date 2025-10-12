#!/usr/bin/env python3
"""
Audio Response Caching System

This module provides caching for TTS audio responses to improve performance
and reduce processing time for repeated text-to-speech conversions.
"""

import hashlib
import json
import logging
import time
import base64
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class CachedAudio:
    """Represents a cached audio response"""
    audio_data: str  # Base64 encoded audio bytes
    text: str
    provider: str
    timestamp: float
    hit_count: int = 1
    audio_format: str = "wav"
    
    def is_expired(self, ttl_seconds: int = 7200) -> bool:  # 2 hours default
        """Check if the cached audio has expired"""
        return (time.time() - self.timestamp) > ttl_seconds
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CachedAudio':
        """Create from dictionary"""
        return cls(**data)

class AudioResponseCache:
    """Caching system for TTS audio responses"""
    
    def __init__(self, cache_file: str = "audio_cache.json", max_cache_size: int = 500):
        self.cache_file = Path(cache_file)
        self.max_cache_size = max_cache_size
        self.cache: Dict[str, CachedAudio] = {}
        self.stats = {
            "hits": 0,
            "misses": 0,
            "total_requests": 0,
            "cache_size": 0
        }
        self._load_cache()
        
    def _create_cache_key(self, text: str, provider: str) -> str:
        """Create a unique cache key for the text and provider"""
        # Normalize text (lowercase, strip whitespace)
        normalized_text = text.lower().strip()
        
        # Create hash from text and provider
        cache_data = {
            "text": normalized_text,
            "provider": provider
        }
        
        cache_string = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_string.encode()).hexdigest()
    
    def get_cached_audio(self, text: str, provider: str) -> Optional[bytes]:
        """Get cached audio for the given text and provider"""
        self.stats["total_requests"] += 1
        
        cache_key = self._create_cache_key(text, provider)
        
        if cache_key in self.cache:
            cached_audio = self.cache[cache_key]
            
            # Check if expired
            if cached_audio.is_expired():
                del self.cache[cache_key]
                self.stats["misses"] += 1
                logger.debug(f"Audio cache expired for key: {cache_key[:8]}...")
                return None
            
            # Update hit count and stats
            cached_audio.hit_count += 1
            self.stats["hits"] += 1
            
            logger.debug(f"Audio cache hit for text: {text[:50]}...")
            
            # Decode base64 audio data
            try:
                audio_bytes = base64.b64decode(cached_audio.audio_data)
                return audio_bytes
            except Exception as e:
                logger.error(f"Failed to decode cached audio: {e}")
                del self.cache[cache_key]
                self.stats["misses"] += 1
                return None
        
        self.stats["misses"] += 1
        logger.debug(f"Audio cache miss for text: {text[:50]}...")
        return None
    
    def cache_audio(self, text: str, provider: str, audio_bytes: bytes, audio_format: str = "wav"):
        """Cache audio response"""
        try:
            cache_key = self._create_cache_key(text, provider)
            
            # Encode audio bytes to base64
            audio_data = base64.b64encode(audio_bytes).decode('utf-8')
            
            cached_audio = CachedAudio(
                audio_data=audio_data,
                text=text,
                provider=provider,
                timestamp=time.time(),
                audio_format=audio_format
            )
            
            self.cache[cache_key] = cached_audio
            self.stats["cache_size"] = len(self.cache)
            
            # Evict oldest entries if cache is too large
            if len(self.cache) > self.max_cache_size:
                self._evict_oldest_entries(len(self.cache) - self.max_cache_size)
            
            logger.debug(f"Cached audio for text: {text[:50]}... (provider: {provider})")
            
            # Save cache periodically
            if self.stats["total_requests"] % 10 == 0:
                self._save_cache()
                
        except Exception as e:
            logger.error(f"Failed to cache audio: {e}")
    
    def _evict_oldest_entries(self, count: int = None):
        """Remove oldest cache entries"""
        if count is None:
            count = max(1, len(self.cache) // 10)  # Remove 10% by default
        
        # Sort by timestamp and remove oldest
        sorted_items = sorted(self.cache.items(), key=lambda x: x[1].timestamp)
        for i in range(min(count, len(sorted_items))):
            cache_key = sorted_items[i][0]
            del self.cache[cache_key]
        
        self.stats["cache_size"] = len(self.cache)
        logger.info(f"Evicted {count} oldest audio cache entries")
    
    def _load_cache(self):
        """Load cache from file"""
        try:
            if self.cache_file.exists():
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                    # Load cache entries
                    cache_data = data.get('cache', {})
                    for key, value in cache_data.items():
                        try:
                            self.cache[key] = CachedAudio.from_dict(value)
                        except Exception as e:
                            logger.warning(f"Failed to load cache entry {key}: {e}")
                    
                    # Load stats
                    self.stats.update(data.get('stats', {}))
                    self.stats["cache_size"] = len(self.cache)
                    
                    logger.info(f"Loaded audio cache with {len(self.cache)} entries")
            else:
                logger.info("No existing audio cache file found, starting fresh")
                
        except Exception as e:
            logger.error(f"Failed to load audio cache: {e}")
            self.cache = {}
    
    def _save_cache(self):
        """Save cache to file"""
        try:
            # Prepare data for saving
            cache_data = {}
            for key, cached_audio in self.cache.items():
                cache_data[key] = cached_audio.to_dict()
            
            data = {
                'cache': cache_data,
                'stats': self.stats,
                'metadata': {
                    'last_saved': time.time(),
                    'version': '1.0'
                }
            }
            
            # Write to file
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
            logger.debug(f"Saved audio cache with {len(self.cache)} entries")
            
        except Exception as e:
            logger.error(f"Failed to save audio cache: {e}")
    
    def clear_cache(self):
        """Clear all cached audio"""
        self.cache.clear()
        self.stats = {
            "hits": 0,
            "misses": 0,
            "total_requests": 0,
            "cache_size": 0
        }
        logger.info("Audio cache cleared successfully")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        hit_rate = 0.0
        if self.stats["total_requests"] > 0:
            hit_rate = self.stats["hits"] / self.stats["total_requests"]
        
        return {
            "cache_size": len(self.cache),
            "max_cache_size": self.max_cache_size,
            "hits": self.stats["hits"],
            "misses": self.stats["misses"],
            "total_requests": self.stats["total_requests"],
            "hit_rate": hit_rate,
            "cache_file": str(self.cache_file)
        }
    
    def cleanup_expired(self):
        """Remove expired cache entries"""
        expired_keys = []
        for key, cached_audio in self.cache.items():
            if cached_audio.is_expired():
                expired_keys.append(key)
        
        for key in expired_keys:
            del self.cache[key]
        
        if expired_keys:
            self.stats["cache_size"] = len(self.cache)
            logger.info(f"Cleaned up {len(expired_keys)} expired audio cache entries")
    
    def save_and_cleanup(self):
        """Save cache and cleanup expired entries"""
        self.cleanup_expired()
        self._save_cache()

# Global cache instance
_audio_cache = AudioResponseCache()

def get_cached_audio(text: str, provider: str) -> Optional[bytes]:
    """Get cached audio for the given text and provider"""
    return _audio_cache.get_cached_audio(text, provider)

def cache_audio(text: str, provider: str, audio_bytes: bytes, audio_format: str = "wav"):
    """Cache audio response"""
    _audio_cache.cache_audio(text, provider, audio_bytes, audio_format)

def get_audio_cache_stats() -> Dict[str, Any]:
    """Get audio cache statistics"""
    return _audio_cache.get_cache_stats()

def cleanup_audio_cache():
    """Cleanup expired audio cache entries"""
    _audio_cache.cleanup_expired()

def save_audio_cache():
    """Save audio cache to file"""
    _audio_cache._save_cache()

def clear_audio_cache():
    """Clear all cached audio"""
    _audio_cache.clear_cache()