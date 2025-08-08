#!/usr/bin/env python3
"""
Intelligent Response Caching System

This module provides smart caching for LLM responses to improve performance
and reduce API costs while maintaining response quality.
"""

import hashlib
import json
import logging
import time
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class CachedResponse:
    """Represents a cached LLM response"""
    content: str
    intent: str
    provider: str
    timestamp: float
    hit_count: int = 1
    response_time: float = 0.0
    context_hash: str = ""
    
    def is_expired(self, ttl_seconds: int = 3600) -> bool:
        """Check if the cached response has expired"""
        return (time.time() - self.timestamp) > ttl_seconds
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CachedResponse':
        """Create from dictionary"""
        return cls(**data)

class IntelligentResponseCache:
    """Smart caching system for LLM responses"""
    
    def __init__(self, cache_file: str = "response_cache.json", max_cache_size: int = 1000):
        self.cache_file = Path(cache_file)
        self.max_cache_size = max_cache_size
        self.cache: Dict[str, CachedResponse] = {}
        self.stats = {
            "hits": 0,
            "misses": 0,
            "saves": 0,
            "evictions": 0
        }
        
        # Load existing cache
        self._load_cache()
        
        # Cache configuration
        self.ttl_seconds = 3600  # 1 hour default TTL
        self.similarity_threshold = 0.85  # For fuzzy matching
        
    def _create_cache_key(self, intent: str, user_text: str, entities: Dict[str, Any], 
                         staff_available: bool, previous_intent: Optional[str] = None) -> str:
        """Create a unique cache key for the request"""
        
        # Normalize inputs for consistent caching
        normalized_text = user_text.lower().strip()
        normalized_entities = {k: str(v).lower() for k, v in (entities or {}).items()}
        
        # Create context for hashing
        context = {
            "intent": intent.lower(),
            "text": normalized_text,
            "entities": normalized_entities,
            "staff_available": staff_available,
            "previous_intent": previous_intent.lower() if previous_intent else None
        }
        
        # Create hash
        context_str = json.dumps(context, sort_keys=True)
        return hashlib.md5(context_str.encode()).hexdigest()
    
    def _create_context_hash(self, intent: str, entities: Dict[str, Any], 
                           staff_available: bool) -> str:
        """Create a hash for similar context matching"""
        context = {
            "intent": intent.lower(),
            "entities": {k: str(v).lower() for k, v in (entities or {}).items()},
            "staff_available": staff_available
        }
        context_str = json.dumps(context, sort_keys=True)
        return hashlib.md5(context_str.encode()).hexdigest()
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two text strings"""
        if not text1 or not text2:
            return 0.0
            
        # Simple word-based similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
            
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _find_similar_response(self, intent: str, user_text: str, entities: Dict[str, Any], 
                              staff_available: bool) -> Optional[CachedResponse]:
        """Find a similar cached response using fuzzy matching"""
        
        context_hash = self._create_context_hash(intent, entities, staff_available)
        best_match = None
        best_similarity = 0.0
        
        for cache_key, cached_response in self.cache.items():
            # Skip expired responses
            if cached_response.is_expired(self.ttl_seconds):
                continue
                
            # Check if context matches
            if cached_response.context_hash != context_hash:
                continue
                
            # Calculate text similarity
            # Extract original text from cache key (this is a simplified approach)
            # In a real implementation, you might store the original text separately
            similarity = self._calculate_text_similarity(user_text, "")
            
            if similarity > best_similarity and similarity >= self.similarity_threshold:
                best_similarity = similarity
                best_match = cached_response
                
        return best_match
    
    def get_cached_response(self, intent: str, user_text: str, entities: Dict[str, Any], 
                          staff_available: bool, previous_intent: Optional[str] = None) -> Optional[str]:
        """Get a cached response if available"""
        
        # Create cache key
        cache_key = self._create_cache_key(intent, user_text, entities, staff_available, previous_intent)
        
        # Check for exact match
        if cache_key in self.cache:
            cached_response = self.cache[cache_key]
            
            # Check if expired
            if cached_response.is_expired(self.ttl_seconds):
                del self.cache[cache_key]
                logger.debug(f"Removed expired cache entry: {cache_key[:8]}...")
            else:
                # Update hit count and stats
                cached_response.hit_count += 1
                self.stats["hits"] += 1
                
                logger.info(f"Cache HIT for intent '{intent}' (hits: {cached_response.hit_count})")
                return cached_response.content
        
        # Try fuzzy matching for similar requests
        similar_response = self._find_similar_response(intent, user_text, entities, staff_available)
        if similar_response:
            similar_response.hit_count += 1
            self.stats["hits"] += 1
            logger.info(f"Cache SIMILAR HIT for intent '{intent}' (hits: {similar_response.hit_count})")
            return similar_response.content
        
        # Cache miss
        self.stats["misses"] += 1
        logger.debug(f"Cache MISS for intent '{intent}'")
        return None
    
    def cache_response(self, intent: str, user_text: str, entities: Dict[str, Any], 
                      staff_available: bool, response_content: str, provider: str, 
                      response_time: float, previous_intent: Optional[str] = None):
        """Cache a new response"""
        
        # Create cache key
        cache_key = self._create_cache_key(intent, user_text, entities, staff_available, previous_intent)
        context_hash = self._create_context_hash(intent, entities, staff_available)
        
        # Create cached response
        cached_response = CachedResponse(
            content=response_content,
            intent=intent,
            provider=provider,
            timestamp=time.time(),
            response_time=response_time,
            context_hash=context_hash
        )
        
        # Check cache size and evict if necessary
        if len(self.cache) >= self.max_cache_size:
            self._evict_oldest_entries()
        
        # Store in cache
        self.cache[cache_key] = cached_response
        self.stats["saves"] += 1
        
        logger.debug(f"Cached response for intent '{intent}' from provider '{provider}'")
        
        # Periodically save to disk
        if self.stats["saves"] % 10 == 0:
            self._save_cache()
    
    def _evict_oldest_entries(self, count: int = None):
        """Evict oldest cache entries"""
        if count is None:
            count = max(1, len(self.cache) // 10)  # Evict 10% of entries
        
        # Sort by timestamp and remove oldest
        sorted_items = sorted(self.cache.items(), key=lambda x: x[1].timestamp)
        
        for i in range(min(count, len(sorted_items))):
            cache_key = sorted_items[i][0]
            del self.cache[cache_key]
            self.stats["evictions"] += 1
        
        logger.info(f"Evicted {count} old cache entries")
    
    def _load_cache(self):
        """Load cache from disk"""
        if not self.cache_file.exists():
            logger.info("No existing cache file found, starting with empty cache")
            return
        
        try:
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            # Convert back to CachedResponse objects
            for cache_key, response_data in cache_data.get("cache", {}).items():
                self.cache[cache_key] = CachedResponse.from_dict(response_data)
            
            # Load stats
            self.stats.update(cache_data.get("stats", {}))
            
            logger.info(f"Loaded {len(self.cache)} cached responses from disk")
            
        except Exception as e:
            logger.error(f"Failed to load cache from disk: {e}")
            self.cache = {}
    
    def _save_cache(self):
        """Save cache to disk"""
        try:
            # Prepare data for JSON serialization
            cache_data = {
                "cache": {k: v.to_dict() for k, v in self.cache.items()},
                "stats": self.stats,
                "metadata": {
                    "last_saved": time.time(),
                    "cache_size": len(self.cache)
                }
            }
            
            # Write to file
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, indent=2, ensure_ascii=False)
            
            logger.debug(f"Saved {len(self.cache)} cached responses to disk")
            
        except Exception as e:
            logger.error(f"Failed to save cache to disk: {e}")
    
    def clear_cache(self):
        """Clear all cached responses"""
        self.cache.clear()
        self.stats = {"hits": 0, "misses": 0, "saves": 0, "evictions": 0}
        logger.info("Cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_requests = self.stats["hits"] + self.stats["misses"]
        hit_rate = (self.stats["hits"] / total_requests * 100) if total_requests > 0 else 0
        
        return {
            "cache_size": len(self.cache),
            "max_cache_size": self.max_cache_size,
            "hit_rate_percent": round(hit_rate, 2),
            "total_hits": self.stats["hits"],
            "total_misses": self.stats["misses"],
            "total_saves": self.stats["saves"],
            "total_evictions": self.stats["evictions"],
            "ttl_seconds": self.ttl_seconds
        }
    
    def cleanup_expired(self):
        """Remove all expired entries"""
        expired_keys = []
        
        for cache_key, cached_response in self.cache.items():
            if cached_response.is_expired(self.ttl_seconds):
                expired_keys.append(cache_key)
        
        for key in expired_keys:
            del self.cache[key]
        
        if expired_keys:
            logger.info(f"Cleaned up {len(expired_keys)} expired cache entries")
        
        return len(expired_keys)
    
    def save_and_cleanup(self):
        """Save cache and cleanup expired entries"""
        self.cleanup_expired()
        self._save_cache()

# Global cache instance
_response_cache = IntelligentResponseCache()

def get_cached_response(intent: str, user_text: str, entities: Dict[str, Any], 
                       staff_available: bool, previous_intent: Optional[str] = None) -> Optional[str]:
    """Get a cached response if available"""
    return _response_cache.get_cached_response(intent, user_text, entities, staff_available, previous_intent)

def cache_response(intent: str, user_text: str, entities: Dict[str, Any], 
                  staff_available: bool, response_content: str, provider: str, 
                  response_time: float, previous_intent: Optional[str] = None):
    """Cache a new response"""
    _response_cache.cache_response(intent, user_text, entities, staff_available, 
                                  response_content, provider, response_time, previous_intent)

def get_cache_stats() -> Dict[str, Any]:
    """Get cache statistics"""
    return _response_cache.get_cache_stats()

def cleanup_cache():
    """Cleanup expired cache entries"""
    return _response_cache.cleanup_expired()

def save_cache():
    """Save cache to disk"""
    _response_cache.save_and_cleanup()

def clear_cache():
    """Clear all cached responses"""
    _response_cache.cache.clear()
    _response_cache.stats = {
        'hits': 0,
        'misses': 0,
        'saves': 0,
        'evictions': 0
    }
    logger.info("Cache cleared successfully")