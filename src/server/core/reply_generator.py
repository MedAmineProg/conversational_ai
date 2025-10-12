# server/core/reply_generator.py

# Enhanced NLU Intent Labels (updated to match the new system)
# Legacy intents (for backward compatibility)
INTENT_LEAVE_MESSAGE = "leave_message"
INTENT_ASK_HOURS = "ask_hours"
INTENT_SPEAK_TO_AGENT = "speak_to_agent"
INTENT_OTHER_REQUEST = "other_request"
INTENT_GREETING = "greeting"
INTENT_GOODBYE = "goodbye"
INTENT_THANK_YOU = "thank_you"
INTENT_GENERAL_INQUIRY = "general_inquiry"
INTENT_PRODUCT_INQUIRY = "product_inquiry"
INTENT_UNCLEAR_REQUEST = "unclear_request"
INTENT_COMPLAINT = "complaint"
INTENT_APPOINTMENT = "appointment"
INTENT_PRICING = "pricing"
INTENT_LOCATION = "location"

# Enhanced NLU Intent Labels (new system)
INTENT_AGENT_AVAILABILITY = "agent_availability"
INTENT_APPOINTMENT_BOOKING = "appointment_booking"
INTENT_MESSAGE_TAKING = "message_taking"
INTENT_INFORMATION_REQUEST = "information_request"
INTENT_TRANSFER_REQUEST = "transfer_request"
INTENT_TECHNICAL_SUPPORT = "technical_support"
INTENT_EMERGENCY = "emergency"

# Import database components
import sys
import os
import asyncio
import logging
import time
from typing import Optional, Dict, Any

# Adjust the path to include the project root directory if reply_generator.py is in a subdirectory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from server.database.db_setup import get_session, KnowledgeBase # Assuming db_setup.py is in a 'database' directory at project root
from sqlalchemy import or_

# LLM Integration imports
try:
    from .llm_manager import CloudLLMManager, QueryComplexity, llm_manager
    from .llm_config import LLMConfig
    from .performance_monitor import performance_monitor
    LLM_AVAILABLE = True
except ImportError as e:
    print(f"Warning: LLM integration not available: {e}")
    LLM_AVAILABLE = False

# Configure logging
logger = logging.getLogger(__name__)

# Global LLM manager instance
_llm_manager = None

class LLMEnhancedReplyGenerator:
    """LLM-Enhanced Reply Generator for intelligent, contextual responses"""
    
    def __init__(self):
        self.llm_manager = None
        self.fallback_mode = True
        self.llm_enabled = LLM_AVAILABLE
        
    async def initialize(self):
        """Initialize LLM manager if available"""
        if not self.llm_enabled:
            logger.info("LLM integration disabled - using template-based responses")
            return
        
        try:
            # Use the global llm_manager instance
            self.llm_manager = llm_manager
            
            # Check if any providers are available
            if not self.llm_manager.providers:
                logger.warning("No LLM providers enabled - using template-based responses")
                self.fallback_mode = True
                return
            
            self.fallback_mode = False
            logger.info(f"LLM integration initialized with {len(self.llm_manager.providers)} provider(s)")
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM manager: {e}")
            self.fallback_mode = True
    
    def _determine_query_complexity(self, intent: str, user_text: str, entities: dict) -> QueryComplexity:
        """Determine query complexity based on intent and content"""
        # Simple intents
        simple_intents = [INTENT_GREETING, INTENT_GOODBYE, INTENT_THANK_YOU, INTENT_ASK_HOURS]
        if intent in simple_intents:
            return QueryComplexity.SIMPLE
        
        # Complex intents
        complex_intents = [INTENT_TECHNICAL_SUPPORT, INTENT_COMPLAINT, INTENT_PRICING]
        if intent in complex_intents:
            return QueryComplexity.COMPLEX
        
        # Reasoning intents
        reasoning_intents = [INTENT_PRODUCT_INQUIRY, INTENT_INFORMATION_REQUEST]
        if intent in reasoning_intents:
            return QueryComplexity.REASONING
        
        # Determine by text length and complexity
        if len(user_text.split()) > 20:
            return QueryComplexity.COMPLEX
        elif len(user_text.split()) > 10:
            return QueryComplexity.MEDIUM
        else:
            return QueryComplexity.SIMPLE
    
    def _create_llm_prompt(self, intent: str, user_text: str, entities: dict, 
                          staff_available: bool, previous_intent: str = None) -> str:
        """Create an enhanced, context-aware prompt for LLM response generation"""
        
        # Import enhanced prompts
        try:
            from .enhanced_prompts import get_enhanced_prompt, get_fallback_prompt
            
            # Use enhanced prompt system
            return get_enhanced_prompt(
                intent=intent,
                user_text=user_text,
                entities=entities or {},
                staff_available=staff_available,
                previous_intent=previous_intent
            )
            
        except ImportError as e:
            logger.warning(f"Enhanced prompts not available, using basic prompt: {e}")
            
            # Fallback to basic prompt system
            context = [
                "You are a professional call center assistant for a business.",
                "Provide helpful, concise, and friendly responses.",
                "Always maintain a professional and courteous tone."
            ]
            
            # Add intent-specific context
            if intent in [INTENT_EMERGENCY, INTENT_TECHNICAL_SUPPORT]:
                context.append("This is an urgent matter requiring immediate attention.")
            elif intent in [INTENT_COMPLAINT]:
                context.append("The caller has a complaint. Be empathetic and solution-focused.")
            elif intent in [INTENT_APPOINTMENT, INTENT_APPOINTMENT_BOOKING]:
                context.append("The caller wants to schedule an appointment. Be helpful with scheduling.")
            
            # Add availability context
            if not staff_available:
                context.append("No agents are currently available. Offer alternatives like callbacks or messages.")
            
            # Add entity context
            if entities:
                entity_info = ", ".join([f"{k}: {v}" for k, v in entities.items()])
                context.append(f"Extracted information: {entity_info}")
            
            # Add previous context
            if previous_intent:
                context.append(f"Previous intent was: {previous_intent}")
            
            # Create the prompt
            prompt = "\n".join(context) + "\n\n"
            prompt += f"Intent: {intent}\n"
            prompt += f"Caller said: \"{user_text}\"\n\n"
            prompt += "Provide a helpful response (keep it under 100 words):"
            
            return prompt
    
    async def generate_llm_response(self, intent: str, user_text: str = "", 
                                  entities: dict = None, staff_available: bool = True, 
                                  previous_intent: str = None) -> Optional[str]:
        """Generate response using LLM with parallel processing and intelligent caching"""
        if self.fallback_mode or not self.llm_manager:
            return None
        
        # Try to get cached response first
        try:
            from .response_cache import get_cached_response, cache_response
            
            cached_response = get_cached_response(
                intent, user_text, entities or {}, staff_available, previous_intent
            )
            
            if cached_response:
                logger.info(f"Using cached response for intent '{intent}'")
                return cached_response
                
        except ImportError:
            logger.debug("Response caching not available")
        
        try:
            # Determine complexity
            complexity = self._determine_query_complexity(intent, user_text, entities or {})
            
            # Create enhanced prompt
            prompt = self._create_llm_prompt(intent, user_text, entities or {}, 
                                           staff_available, previous_intent)
            
            # Generate response using parallel processing
            start_time = time.time()
            response = await self._generate_parallel_llm_response(
                prompt=prompt,
                complexity=complexity,
                intent=intent
            )
            response_time = time.time() - start_time
            
            # Record performance metrics if monitoring is available
            if LLM_AVAILABLE and response:
                try:
                    # Determine which provider was used (simplified)
                    provider_used = "unknown"
                    model_used = "unknown"
                    tokens_used = 0
                    cost = 0.0
                    
                    if hasattr(response, 'provider'):
                        provider_used = response.provider
                    if hasattr(response, 'model'):
                        model_used = response.model
                    if hasattr(response, 'tokens_used'):
                        tokens_used = response.tokens_used or 0
                    if hasattr(response, 'cost'):
                        cost = response.cost or 0.0
                    
                    performance_monitor.record_request(
                        provider=provider_used,
                        model=model_used,
                        intent=intent,
                        response_time=response_time,
                        tokens_used=tokens_used,
                        cost=cost,
                        success=True,
                        complexity=complexity.value if hasattr(complexity, 'value') else str(complexity)
                    )
                except Exception as monitor_error:
                    logger.debug(f"Performance monitoring failed: {monitor_error}")
            
            if response and response.strip():
                response_content = response.strip()
                
                # Cache the response
                try:
                    cache_response(
                        intent, user_text, entities or {}, staff_available, 
                        response_content, "parallel", response_time, previous_intent
                    )
                except:
                    pass  # Don't fail if caching fails
                
                logger.info(f"LLM response generated using parallel processing ({response_time:.2f}s)")
                return response_content
            
        except Exception as e:
            logger.error(f"LLM response generation failed: {e}")
        
        return None
    
    async def _generate_parallel_llm_response(self, prompt: str, complexity: 'QueryComplexity', intent: str) -> Optional[str]:
        """Generate response using multiple LLM providers in parallel for faster results"""
        try:
            # Create tasks for multiple providers
            tasks = []
            
            # Primary task with main LLM manager
            primary_task = asyncio.create_task(
                self.llm_manager.generate_response(
                    prompt, 
                    complexity=complexity
                )
            )
            tasks.append(("primary", primary_task))
            
            # Add backup tasks for faster providers (if available)
            # This creates redundancy for better reliability and speed
            if hasattr(self.llm_manager, 'get_fast_providers'):
                fast_providers = self.llm_manager.get_fast_providers()
                for provider_name in fast_providers[:2]:  # Limit to 2 additional providers
                    backup_task = asyncio.create_task(
                        self.llm_manager.generate_response_with_provider(
                            prompt=prompt,
                            provider=provider_name,
                            complexity=complexity
                        )
                    )
                    tasks.append((f"backup_{provider_name}", backup_task))
            
            # Wait for the first successful response
            for completed_task in asyncio.as_completed([task for _, task in tasks], timeout=8.0):
                try:
                    response = await completed_task
                    if response and (hasattr(response, 'content') and response.content.strip() or isinstance(response, str) and response.strip()):
                        # Cancel remaining tasks to save resources
                        for task_name, task in tasks:
                            if not task.done():
                                task.cancel()
                        
                        # Extract content based on response type
                        if hasattr(response, 'content'):
                            content = response.content.strip()
                        else:
                            content = response.strip()
                        
                        logger.debug(f"Got parallel LLM response for intent: {intent}")
                        return content
                except Exception as task_error:
                    logger.debug(f"Parallel LLM task failed: {task_error}")
                    continue
            
            # If no task succeeded, return None
            logger.warning(f"All parallel LLM tasks failed for intent: {intent}")
            return None
            
        except asyncio.TimeoutError:
            logger.warning(f"Parallel LLM generation timed out for intent: {intent}")
            return None
        except Exception as e:
            logger.error(f"Parallel LLM generation failed: {e}")
            return None
    
    async def generate_enhanced_response(self, intent: str, user_text: str = "", 
                                       entities: dict = None, staff_available: bool = True, 
                                       previous_intent: str = None) -> str:
        """Generate enhanced response with LLM fallback to templates"""
        
        # Try LLM first for ALL intents to ensure consistent quality
        # Only skip LLM for very simple cases without user text
        if user_text or intent not in ["goodbye", "thank_you"]:
            llm_response = await self.generate_llm_response(
                intent, user_text, entities, staff_available, previous_intent
            )
            if llm_response:
                return llm_response
        
        # Fallback to template-based response only when LLM fails
        return await generate_template_response(
            intent, user_text, entities, staff_available, previous_intent
        )

# Global instance
_enhanced_generator = LLMEnhancedReplyGenerator()

# Intent mapping for backward compatibility and enhanced NLU integration
class IntentMapper:
    """Maps between legacy intents and enhanced NLU intents for backward compatibility."""
    
    # Mapping from enhanced NLU intents to legacy intents
    ENHANCED_TO_LEGACY = {
        INTENT_AGENT_AVAILABILITY: INTENT_SPEAK_TO_AGENT,
        INTENT_APPOINTMENT_BOOKING: INTENT_APPOINTMENT,
        INTENT_MESSAGE_TAKING: INTENT_LEAVE_MESSAGE,
        INTENT_INFORMATION_REQUEST: INTENT_GENERAL_INQUIRY,
        INTENT_TRANSFER_REQUEST: INTENT_SPEAK_TO_AGENT,
        INTENT_TECHNICAL_SUPPORT: INTENT_OTHER_REQUEST,
        INTENT_EMERGENCY: INTENT_SPEAK_TO_AGENT
    }
    
    # Mapping from legacy intents to enhanced NLU intents
    LEGACY_TO_ENHANCED = {
        INTENT_SPEAK_TO_AGENT: INTENT_AGENT_AVAILABILITY,
        INTENT_APPOINTMENT: INTENT_APPOINTMENT_BOOKING,
        INTENT_LEAVE_MESSAGE: INTENT_MESSAGE_TAKING,
        INTENT_GENERAL_INQUIRY: INTENT_INFORMATION_REQUEST,
        INTENT_OTHER_REQUEST: INTENT_INFORMATION_REQUEST
    }
    
    @classmethod
    def normalize_intent(cls, intent: str) -> str:
        """Normalize intent to ensure compatibility between systems."""
        # If it's already a known intent, return as-is
        if intent in RESPONSE_TEMPLATES:
            return intent
        
        # Try to map from enhanced to legacy
        if intent in cls.ENHANCED_TO_LEGACY:
            return cls.ENHANCED_TO_LEGACY[intent]
        
        # Try to map from legacy to enhanced
        if intent in cls.LEGACY_TO_ENHANCED:
            return cls.LEGACY_TO_ENHANCED[intent]
        
        # Return original if no mapping found
        return intent
    
    @classmethod
    def get_enhanced_intent(cls, intent: str) -> str:
        """Get the enhanced NLU version of an intent."""
        return cls.LEGACY_TO_ENHANCED.get(intent, intent)
    
    @classmethod
    def get_legacy_intent(cls, intent: str) -> str:
        """Get the legacy version of an intent."""
        return cls.ENHANCED_TO_LEGACY.get(intent, intent)

# Enhanced Response Templates with contextual, professional responses
RESPONSE_TEMPLATES = {
    # Legacy intent support (backward compatibility)
    INTENT_LEAVE_MESSAGE: "I'd be happy to take a message for you. Please tell me who the message is for and what you'd like me to relay.",
    INTENT_ASK_HOURS: "Our business hours are Monday through Friday, 9:00 AM to 5:00 PM. We're closed on weekends and public holidays. Is there anything else I can help you with?",
    INTENT_SPEAK_TO_AGENT: "I'll connect you with an available agent right away. Please hold for just a moment while I transfer your call.",
    INTENT_OTHER_REQUEST: "I want to make sure I understand your request correctly. Could you please provide a bit more detail, or would you prefer to speak with one of our specialists?",
    INTENT_GREETING: "Hello! Thank you for calling. I'm here to assist you today. How may I help you?",
    INTENT_GOODBYE: "Thank you for calling! Have a wonderful day, and please don't hesitate to contact us again if you need anything.",
    INTENT_THANK_YOU: "You're very welcome! I'm glad I could help. Is there anything else I can assist you with today?",
    INTENT_GENERAL_INQUIRY: "I'll be happy to help you with that information. Let me check our resources for you right away.",
    INTENT_PRODUCT_INQUIRY: "I'd be glad to help you learn more about our products. Let me find the most current information for you.",
    INTENT_UNCLEAR_REQUEST: "I apologize, but I didn't quite catch that. Could you please repeat your request? If you're having trouble with the connection, I can also connect you directly with an agent.",
    INTENT_COMPLAINT: "I sincerely apologize for any inconvenience you've experienced. I want to make sure we address your concern properly. Let me either help resolve this directly or connect you with a specialist who can assist you.",
    INTENT_APPOINTMENT: "I'll be happy to help you schedule an appointment. Let me check our availability and connect you with our scheduling team to find the best time for you.",
    INTENT_PRICING: "I can certainly help you with pricing information. Let me access our current rates and options for you, or connect you with our sales team for detailed pricing.",
    INTENT_LOCATION: "I'd be happy to provide you with our location and contact information. Let me get those details for you right now.",
    
    # Enhanced NLU Intent Templates (new system with improved responses)
    INTENT_AGENT_AVAILABILITY: "I'll check for an available agent to assist you personally. Please hold for just a moment while I connect you with the next available representative.",
    INTENT_APPOINTMENT_BOOKING: "I'd be delighted to help you schedule an appointment. Let me connect you with our booking specialist who can check availability and find the perfect time that works for your schedule.",
    INTENT_MESSAGE_TAKING: "I'll be happy to take a detailed message for you. Please let me know who this message is for and what you'd like me to convey, and I'll make sure they receive it promptly.",
    INTENT_INFORMATION_REQUEST: "I'm here to help you find the information you need. Let me search our knowledge base and provide you with the most accurate and up-to-date details.",
    INTENT_TRANSFER_REQUEST: "Absolutely, I'll transfer you to the appropriate department right away. Please hold for just a moment while I connect you with the right specialist.",
    INTENT_TECHNICAL_SUPPORT: "I understand you need technical assistance. Let me connect you with our technical support team who can provide expert help with your specific issue.",
    INTENT_EMERGENCY: "I understand this is urgent. Let me immediately connect you with someone who can provide immediate assistance. Please stay on the line."
}

# Add new contextual intents if you define them
INTENT_CONFIRM = "confirm_action"
INTENT_DENY = "deny_action"

# Update RESPONSE_TEMPLATES for these if they have simple default responses
# RESPONSE_TEMPLATES[INTENT_CONFIRM] = "Okay, proceeding."
# RESPONSE_TEMPLATES[INTENT_DENY] = "Okay, cancelling that."

async def query_knowledge_base(query_text: str) -> str:
    """Enhanced knowledge base query with improved keyword matching and relevance scoring."""
    session = get_session()
    try:
        # Enhanced keyword processing
        keywords = [keyword.strip().lower() for keyword in query_text.lower().split() if len(keyword.strip()) > 2]
        
        if not keywords:
            return None

        # Create search patterns for better matching
        search_patterns = []
        for keyword in keywords:
            search_patterns.append(f"%{keyword}%")
        
        # Search in topic, question_keywords, and answer fields
        conditions = []
        for pattern in search_patterns:
            conditions.append(KnowledgeBase.topic.ilike(pattern))
            conditions.append(KnowledgeBase.question_keywords.ilike(pattern))
            conditions.append(KnowledgeBase.answer.ilike(pattern))

        # Execute query with OR conditions
        result = session.query(KnowledgeBase).filter(or_(*conditions)).first()
        
        if result:
            return result.answer
        return None
    except Exception as e:
        print(f"Enhanced KB Query Error: {e}")
        return None
    finally:
        session.close()

async def generate_template_response(intent: str, user_text: str = "", entities: dict = None, staff_available: bool = True, previous_intent: str = None) -> str:
    """
    Enhanced response generator with intelligent intent mapping and contextual responses.
    
    Args:
        intent (str): The classified intent from enhanced NLU.
        user_text (str, optional): The original transcribed text from the user.
        entities (dict, optional): Extracted entities from NLU.
        staff_available (bool, optional): Whether staff/agent is available.
        previous_intent (str, optional): Previous intent for contextual responses.

    Returns:
        str: The generated contextual text response.
    """
    print(f"Template Reply Generator: Received intent='{intent}', user_text='{user_text[:50] if user_text else 'None'}...', staff_available={staff_available}")
    
    # Normalize intent for backward compatibility
    original_intent = intent
    normalized_intent = IntentMapper.normalize_intent(intent)
    
    if original_intent != normalized_intent:
        print(f"Intent mapped: '{original_intent}' -> '{normalized_intent}'")
    
    intent = normalized_intent
    
    # Normalize entities
    if entities is None:
        entities = {}
    
    # Handle knowledge base queries for information requests
    knowledge_intents = [
        INTENT_GENERAL_INQUIRY, INTENT_PRODUCT_INQUIRY, INTENT_INFORMATION_REQUEST,
        INTENT_PRICING, INTENT_LOCATION, INTENT_TECHNICAL_SUPPORT
    ]
    
    if intent in knowledge_intents and user_text:
        kb_response = await query_knowledge_base(user_text)
        if kb_response:
            return f"{kb_response} Is there anything else I can help you with?"
    
    # Handle agent availability with intelligent routing
    agent_intents = [
        INTENT_SPEAK_TO_AGENT, INTENT_AGENT_AVAILABILITY, INTENT_TRANSFER_REQUEST,
        INTENT_EMERGENCY, INTENT_TECHNICAL_SUPPORT, INTENT_COMPLAINT
    ]
    
    if intent in agent_intents:
        if intent == INTENT_EMERGENCY:
            return RESPONSE_TEMPLATES[INTENT_EMERGENCY]
        elif staff_available:
            return RESPONSE_TEMPLATES.get(intent, RESPONSE_TEMPLATES[INTENT_AGENT_AVAILABILITY])
        else:
            return "I apologize, but all our agents are currently assisting other customers. Would you like to leave a detailed message, and we'll have someone call you back as soon as possible?"
    
    # Handle appointment booking with enhanced context
    if intent in [INTENT_APPOINTMENT, INTENT_APPOINTMENT_BOOKING]:
        if entities.get('time') or entities.get('date'):
            time_info = entities.get('time', '') + ' ' + entities.get('date', '')
            return f"I'd be happy to help you schedule an appointment for {time_info.strip()}. Let me connect you with our booking specialist to confirm availability."
        return RESPONSE_TEMPLATES.get(intent, RESPONSE_TEMPLATES[INTENT_APPOINTMENT_BOOKING])
    
    # Handle message taking with entity extraction
    if intent in [INTENT_LEAVE_MESSAGE, INTENT_MESSAGE_TAKING]:
        if entities.get('name'):
            return f"I'll be happy to take a message for {entities['name']}. Please tell me what you'd like me to relay to them."
        return RESPONSE_TEMPLATES.get(intent, RESPONSE_TEMPLATES[INTENT_MESSAGE_TAKING])
    
    # Handle contextual confirmations and denials
    if intent == INTENT_CONFIRM:
        if previous_intent in agent_intents:
            return "Perfect! Let me connect you with an agent right away. Please hold for just a moment."
        elif previous_intent in [INTENT_APPOINTMENT, INTENT_APPOINTMENT_BOOKING]:
            return "Excellent! Let me finalize that appointment for you. Please hold while I confirm the details."
        elif previous_intent in [INTENT_LEAVE_MESSAGE, INTENT_MESSAGE_TAKING]:
            return "Great! Please go ahead and tell me your message, and I'll make sure it gets delivered promptly."
        return "Thank you for confirming. Let me proceed with that for you."
    
    if intent == INTENT_DENY:
        if previous_intent in agent_intents:
            return "No problem at all. Is there anything else I can help you with today?"
        elif previous_intent in [INTENT_APPOINTMENT, INTENT_APPOINTMENT_BOOKING]:
            return "That's perfectly fine. Would you like to look at different times, or is there something else I can help you with?"
        return "I understand. Is there anything else I can assist you with today?"
    
    # Enhanced complaint handling
    if intent == INTENT_COMPLAINT:
        urgency_keywords = ['urgent', 'emergency', 'immediately', 'asap', 'critical']
        if any(keyword in user_text.lower() for keyword in urgency_keywords):
            return "I understand this is urgent and I sincerely apologize for the inconvenience. Let me immediately connect you with a senior specialist who can address this right away."
        return RESPONSE_TEMPLATES[INTENT_COMPLAINT]
    
    # Get base response from templates
    response = RESPONSE_TEMPLATES.get(intent, "")
    
    # Fallback handling with enhanced logic
    if not response:
        if user_text:
            # Try knowledge base as last resort
            kb_response = await query_knowledge_base(user_text)
            if kb_response:
                return f"{kb_response} If you need further assistance, I can connect you with a specialist."
        
        # Ultimate fallback with helpful options
        return "I want to make sure I provide you with the best assistance. Could you please rephrase your request, or would you like me to connect you with one of our specialists who can help you directly?"
    
    # Add personalization if name entity is available
    if entities.get('name') and intent not in [INTENT_LEAVE_MESSAGE, INTENT_MESSAGE_TAKING]:
        response = response.replace("you", f"you, {entities['name']}", 1)
    
    print(f"Template Reply Generator: Generated response='{response[:100]}...'")
    return response

async def generate_response_text(intent: str, user_text: str = "", entities: dict = None, staff_available: bool = True, previous_intent: str = None) -> str:
    """
    Main response generation function with LLM enhancement.
    
    This function first attempts to use LLM for intelligent responses,
    then falls back to template-based responses if needed.
    
    Args:
        intent (str): The classified intent from enhanced NLU.
        user_text (str, optional): The original transcribed text from the user.
        entities (dict, optional): Extracted entities from NLU.
        staff_available (bool, optional): Whether staff/agent is available.
        previous_intent (str, optional): Previous intent for contextual responses.

    Returns:
        str: The generated contextual text response.
    """
    global _enhanced_generator
    
    # Initialize LLM generator if not already done
    if _enhanced_generator.llm_manager is None and _enhanced_generator.llm_enabled:
        try:
            await _enhanced_generator.initialize()
        except Exception as e:
            logger.error(f"Failed to initialize LLM generator: {e}")
    
    # Generate enhanced response
    try:
        response = await _enhanced_generator.generate_enhanced_response(
            intent, user_text, entities, staff_available, previous_intent
        )
        
        print(f"Enhanced Reply Generator: Generated response='{response[:100]}...'")
        return response
        
    except Exception as e:
        logger.error(f"Enhanced response generation failed: {e}")
        
        # Ultimate fallback to template response
        return await generate_template_response(
            intent, user_text, entities, staff_available, previous_intent
        )

async def initialize_llm_integration():
    """
    Initialize LLM integration for the reply generator.
    Call this during application startup.
    """
    global _enhanced_generator
    
    try:
        await _enhanced_generator.initialize()
        if not _enhanced_generator.fallback_mode:
            logger.info("✅ LLM-enhanced reply generation is ready")
        else:
            logger.info("⚠️ Using template-based reply generation (LLM not available)")
    except Exception as e:
        logger.error(f"Failed to initialize LLM integration: {e}")

def get_llm_status() -> Dict[str, Any]:
    """
    Get current LLM integration status.
    
    Returns:
        Dict containing LLM status information.
    """
    global _enhanced_generator
    
    return {
        "llm_available": LLM_AVAILABLE,
        "llm_enabled": _enhanced_generator.llm_enabled,
        "fallback_mode": _enhanced_generator.fallback_mode,
        "manager_initialized": _enhanced_generator.llm_manager is not None
    }

# Global instance of the enhanced generator
_enhanced_generator = LLMEnhancedReplyGenerator()

# Example usage and testing
if __name__ == "__main__":
    import asyncio
    
    async def test_responses():
        """Test both template and LLM-enhanced responses"""
        
        # Initialize LLM integration
        await initialize_llm_integration()
        
        # Print LLM status
        status = get_llm_status()
        print(f"LLM Status: {status}")
        
        test_cases = [
            (INTENT_GREETING, "Hello there!", {}, True),
            (INTENT_GENERAL_INQUIRY, "What services do you offer?", {}, True),
            (INTENT_TECHNICAL_SUPPORT, "I'm having trouble with my account login", {}, True),
            (INTENT_COMPLAINT, "I'm very unhappy with the service I received", {}, True),
            (INTENT_APPOINTMENT, "I need to schedule an appointment for next week", {'time': 'next week'}, True),
            (INTENT_SPEAK_TO_AGENT, "Can I talk to someone?", {}, False),
            ("unknown_intent", "This is a complex query about something unusual", {}, True),
        ]
        
        print("\n" + "="*80)
        print("TESTING ENHANCED REPLY GENERATOR")
        print("="*80)
        
        for intent, user_text, entities, staff_status in test_cases:
            print(f"\n🔄 Testing: {intent}")
            print(f"   Input: '{user_text}'")
            print(f"   Staff Available: {staff_status}")
            
            try:
                response = await generate_response_text(intent, user_text, entities, staff_status)
                print(f"   ✅ Response: {response}")
            except Exception as e:
                print(f"   ❌ Error: {e}")
    
    asyncio.run(test_responses())