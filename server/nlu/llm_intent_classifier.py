import asyncio
import json
import logging
from typing import Tuple, Dict, Any, Optional, List
from functools import lru_cache
import time

# Import LLM manager
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.llm_manager import llm_manager, QueryComplexity

# Import existing intent definitions for compatibility
from .intent_classifier import (
    INTENT_LEAVE_MESSAGE, INTENT_ASK_HOURS, INTENT_SPEAK_TO_AGENT,
    INTENT_GREETING, INTENT_GOODBYE, INTENT_THANK_YOU, INTENT_CONFIRM,
    INTENT_DENY, INTENT_OTHER_REQUEST, INTENT_GENERAL_INQUIRY,
    INTENT_PRODUCT_INQUIRY
)

# Additional enhanced intents
INTENT_COMPLAINT = "complaint"
INTENT_APPOINTMENT = "appointment"
INTENT_PRICING = "pricing"
INTENT_LOCATION = "location"
INTENT_EMERGENCY = "emergency"
INTENT_TECHNICAL_SUPPORT = "technical_support"
INTENT_AGENT_AVAILABILITY = "agent_availability"
INTENT_APPOINTMENT_BOOKING = "appointment_booking"
INTENT_MESSAGE_TAKING = "message_taking"
INTENT_INFORMATION_REQUEST = "information_request"
INTENT_TRANSFER_REQUEST = "transfer_request"
INTENT_UNCLEAR_REQUEST = "unclear_request"

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# All available intents for LLM classification
ALL_INTENTS = [
    INTENT_GREETING, INTENT_GOODBYE, INTENT_THANK_YOU,
    INTENT_LEAVE_MESSAGE, INTENT_ASK_HOURS, INTENT_SPEAK_TO_AGENT,
    INTENT_CONFIRM, INTENT_DENY, INTENT_GENERAL_INQUIRY,
    INTENT_PRODUCT_INQUIRY, INTENT_COMPLAINT, INTENT_APPOINTMENT,
    INTENT_PRICING, INTENT_LOCATION, INTENT_EMERGENCY,
    INTENT_TECHNICAL_SUPPORT, INTENT_AGENT_AVAILABILITY,
    INTENT_APPOINTMENT_BOOKING, INTENT_MESSAGE_TAKING,
    INTENT_INFORMATION_REQUEST, INTENT_TRANSFER_REQUEST,
    INTENT_UNCLEAR_REQUEST, INTENT_OTHER_REQUEST
]

# Intent descriptions for better LLM understanding
INTENT_DESCRIPTIONS = {
    INTENT_GREETING: "User is greeting or starting a conversation",
    INTENT_GOODBYE: "User is ending the conversation or saying goodbye",
    INTENT_THANK_YOU: "User is expressing gratitude or thanks",
    INTENT_LEAVE_MESSAGE: "User wants to leave a message for someone",
    INTENT_ASK_HOURS: "User is asking about business hours or operating times",
    INTENT_SPEAK_TO_AGENT: "User wants to speak to a human agent or representative",
    INTENT_CONFIRM: "User is confirming or agreeing to something (yes, sure, okay)",
    INTENT_DENY: "User is denying or disagreeing with something (no, nope, don't)",
    INTENT_GENERAL_INQUIRY: "User has a general question or inquiry about services",
    INTENT_PRODUCT_INQUIRY: "User is asking about specific products or product details",
    INTENT_COMPLAINT: "User is expressing dissatisfaction or making a complaint",
    INTENT_APPOINTMENT: "User wants to schedule, modify, or ask about appointments",
    INTENT_PRICING: "User is asking about costs, prices, or fees",
    INTENT_LOCATION: "User is asking about location, address, or directions",
    INTENT_EMERGENCY: "User has an urgent or emergency situation",
    INTENT_TECHNICAL_SUPPORT: "User needs technical help or support",
    INTENT_AGENT_AVAILABILITY: "User is checking if agents are available",
    INTENT_APPOINTMENT_BOOKING: "User specifically wants to book an appointment",
    INTENT_MESSAGE_TAKING: "User wants to record or take a message",
    INTENT_INFORMATION_REQUEST: "User is requesting specific information",
    INTENT_TRANSFER_REQUEST: "User wants to be transferred to another department",
    INTENT_UNCLEAR_REQUEST: "User's request is unclear or ambiguous",
    INTENT_OTHER_REQUEST: "User's request doesn't fit other categories"
}

class LLMIntentClassifier:
    """
    LLM-powered intent classifier that uses the cloud LLM manager
    for more accurate and context-aware intent classification.
    """
    
    def __init__(self, rate_limit_delay: float = 1.0):
        self.confidence_threshold = 0.7
        self.cache_ttl = 300  # 5 minutes cache
        self._cache = {}
        self.rate_limit_delay = rate_limit_delay
        self.last_request_time = 0
        logger.info(f"LLM Intent Classifier initialized with {rate_limit_delay}s rate limit")
    
    def _get_cache_key(self, text: str, previous_intent: Optional[str] = None) -> str:
        """Generate cache key for the request"""
        return f"{text.lower().strip()}_{previous_intent or 'none'}"
    
    def _is_cache_valid(self, timestamp: float) -> bool:
        """Check if cache entry is still valid"""
        return time.time() - timestamp < self.cache_ttl
    
    def _create_classification_prompt(self, text: str, previous_intent: Optional[str] = None) -> str:
        """
        Create a structured prompt for intent classification.
        """
        # Create intent list with descriptions
        intent_list = "\n".join([
            f"- {intent}: {INTENT_DESCRIPTIONS[intent]}"
            for intent in ALL_INTENTS
        ])
        
        context_info = ""
        if previous_intent:
            context_info = f"\nPrevious Intent Context: The user's previous intent was '{previous_intent}'. Consider this context when classifying."
        
        prompt = f"""You are an expert intent classifier for a call assistant system. Your task is to classify the user's message into one of the predefined intents.

User Message: "{text}"{context_info}

Available Intents:
{intent_list}

Instructions:
1. Analyze the user's message carefully
2. Consider the context if provided
3. Choose the most appropriate intent from the list above
4. Provide a confidence score between 0.0 and 1.0
5. If the message is unclear or doesn't fit well, use 'unclear_request' or 'other_request'

Respond in this exact JSON format:
{{
    "intent": "selected_intent",
    "confidence": 0.95,
    "reasoning": "Brief explanation of why this intent was chosen"
}}

Response:"""
        
        return prompt
    
    async def _classify_with_llm(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, float, str]:
        """
        Use LLM to classify the intent.
        """
        try:
            # Rate limiting: wait if needed
            current_time = time.time()
            time_since_last = current_time - self.last_request_time
            if time_since_last < self.rate_limit_delay:
                wait_time = self.rate_limit_delay - time_since_last
                logger.info(f"⏱️  Rate limiting: Waiting {wait_time:.1f}s before next LLM call")
                await asyncio.sleep(wait_time)
            
            self.last_request_time = time.time()
            
            prompt = self._create_classification_prompt(text, previous_intent)
            
            # Use LLM manager for classification
            response = await llm_manager.generate_response(
                prompt=prompt,
                complexity=QueryComplexity.SIMPLE  # Intent classification is a simple task
            )
            
            # Parse the JSON response
            response_text = response.content.strip()
            
            # Try to extract JSON from the response
            if response_text.startswith('```json'):
                response_text = response_text.split('```json')[1].split('```')[0].strip()
            elif response_text.startswith('```'):
                response_text = response_text.split('```')[1].split('```')[0].strip()
            
            try:
                result = json.loads(response_text)
                intent = result.get('intent', INTENT_OTHER_REQUEST)
                confidence = float(result.get('confidence', 0.5))
                reasoning = result.get('reasoning', 'No reasoning provided')
                
                # Validate intent
                if intent not in ALL_INTENTS:
                    logger.warning(f"LLM returned invalid intent '{intent}', using other_request")
                    intent = INTENT_OTHER_REQUEST
                    confidence = 0.3
                
                logger.info(f"LLM classification: '{text}' -> {intent} (confidence: {confidence:.2f})")
                logger.debug(f"LLM reasoning: {reasoning}")
                
                return intent, confidence, reasoning
                
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse LLM response as JSON: {e}")
                logger.error(f"Raw response: {response_text}")
                return INTENT_OTHER_REQUEST, 0.3, "JSON parsing failed"
                
        except Exception as e:
            logger.error(f"Error in LLM classification: {e}")
            return INTENT_OTHER_REQUEST, 0.2, f"LLM error: {str(e)}"
    
    def _extract_entities(self, text: str, intent: str) -> Dict[str, Any]:
        """
        Extract entities based on the classified intent.
        This is a simple implementation - could be enhanced with NER models.
        """
        entities = {}
        text_lower = text.lower()
        
        # Extract names for message-related intents
        if intent in [INTENT_LEAVE_MESSAGE, INTENT_MESSAGE_TAKING]:
            import re
            name_patterns = [
                r"(?:message for|for|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
                r"(?:tell|ask)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+that"
            ]
            for pattern in name_patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match and match.group(1):
                    entities['name'] = match.group(1).strip()
                    break
        
        # Extract time/date for appointment intents
        if intent in [INTENT_APPOINTMENT, INTENT_APPOINTMENT_BOOKING]:
            import re
            time_patterns = [
                r"(\d{1,2}:\d{2}\s*(?:am|pm)?)",
                r"(\d{1,2}\s*(?:am|pm))",
                r"(morning|afternoon|evening|noon)"
            ]
            for pattern in time_patterns:
                match = re.search(pattern, text_lower)
                if match:
                    entities['time'] = match.group(1)
                    break
            
            date_patterns = [
                r"(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
                r"(\d{1,2}/\d{1,2}(?:/\d{2,4})?)",
                r"(next week|this week)"
            ]
            for pattern in date_patterns:
                match = re.search(pattern, text_lower)
                if match:
                    entities['date'] = match.group(1)
                    break
        
        return entities
    
    async def classify_intent_and_extract_entities(
        self, 
        text: str, 
        previous_intent: Optional[str] = None
    ) -> Tuple[str, Dict[str, Any], float]:
        """
        Classify intent and extract entities using LLM.
        
        Args:
            text (str): The user's input text
            previous_intent (Optional[str]): Previous intent for context
        
        Returns:
            Tuple[str, Dict[str, Any], float]: (intent, entities, confidence)
        """
        if not text or not text.strip():
            return INTENT_UNCLEAR_REQUEST, {}, 0.1
        
        text = text.strip()
        
        # Check cache first
        cache_key = self._get_cache_key(text, previous_intent)
        if cache_key in self._cache:
            cached_result, timestamp = self._cache[cache_key]
            if self._is_cache_valid(timestamp):
                logger.debug(f"Cache hit for: {text}")
                return cached_result
            else:
                # Remove expired cache entry
                del self._cache[cache_key]
        
        # Classify with LLM
        intent, confidence, reasoning = await self._classify_with_llm(text, previous_intent)
        
        # Extract entities
        entities = self._extract_entities(text, intent)
        
        # Cache the result
        result = (intent, entities, confidence)
        self._cache[cache_key] = (result, time.time())
        
        logger.info(f"Final classification: '{text}' -> Intent: {intent}, Entities: {entities}, Confidence: {confidence:.2f}")
        
        return result
    
    def clear_cache(self):
        """Clear the classification cache"""
        self._cache.clear()
        logger.info("LLM Intent Classifier cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        valid_entries = sum(1 for _, (_, timestamp) in self._cache.items() 
                          if self._is_cache_valid(timestamp))
        return {
            "total_entries": len(self._cache),
            "valid_entries": valid_entries,
            "cache_ttl": self.cache_ttl
        }

# Global instance for easy import
llm_intent_classifier = LLMIntentClassifier()

# Compatibility function for existing code
def classify_intent_and_extract_entities(
    text: str, 
    previous_intent: Optional[str] = None
) -> Tuple[str, Dict[str, Any], float]:
    """
    Synchronous wrapper for the async LLM intent classifier.
    Note: This will run the async function in a new event loop.
    """
    try:
        # Try to get the current event loop
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # If we're already in an async context, we can't use run()
            # This is a limitation - in production, you should use the async version
            logger.warning("Cannot run async classification in existing event loop. Using fallback.")
            return INTENT_OTHER_REQUEST, {}, 0.3
        else:
            return loop.run_until_complete(
                llm_intent_classifier.classify_intent_and_extract_entities(text, previous_intent)
            )
    except RuntimeError:
        # No event loop exists, create one
        return asyncio.run(
            llm_intent_classifier.classify_intent_and_extract_entities(text, previous_intent)
        )

# Example usage and testing
if __name__ == "__main__":
    async def test_classifier():
        classifier = LLMIntentClassifier()
        
        test_cases = [
            "Hello there, how are you?",
            "I want to speak to an agent please",
            "Can I leave a message for John?",
            "What are your business hours?",
            "I have a complaint about my service",
            "I'd like to schedule an appointment",
            "How much does this cost?",
            "Where are you located?",
            "This is an emergency!",
            "I need technical support",
            "Yes, that sounds good",
            "No, I don't want that",
            "Thank you for your help",
            "Goodbye"
        ]
        
        print("Testing LLM Intent Classifier:")
        print("=" * 50)
        
        for text in test_cases:
            intent, entities, confidence = await classifier.classify_intent_and_extract_entities(text)
            print(f"Text: '{text}'")
            print(f"  -> Intent: {intent} (confidence: {confidence:.2f})")
            print(f"  -> Entities: {entities}")
            print()
        
        # Test cache stats
        stats = classifier.get_cache_stats()
        print(f"Cache stats: {stats}")
    
    # Run the test
    asyncio.run(test_classifier())