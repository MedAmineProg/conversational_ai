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

# Adjust the path to include the project root directory if reply_generator.py is in a subdirectory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from database.db_setup import get_session, KnowledgeBase # Assuming db_setup.py is in a 'database' directory at project root
from sqlalchemy import or_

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

async def generate_response_text(intent: str, user_text: str = "", entities: dict = None, staff_available: bool = True, previous_intent: str = None) -> str:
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
    print(f"Enhanced Reply Generator: Received intent='{intent}', user_text='{user_text[:50] if user_text else 'None'}...', staff_available={staff_available}")
    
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
    
    print(f"Enhanced Reply Generator: Generated response='{response[:100]}...'")
    return response

# Example usage (for testing this module directly):
# if __name__ == "__main__":
#     import asyncio
#     async def test_responses():
#         test_cases = [
#             (INTENT_LEAVE_MESSAGE, {}, True),
#             (INTENT_ASK_HOURS, {}, True),
#             (INTENT_SPEAK_TO_AGENT, {}, True),
#             (INTENT_SPEAK_TO_AGENT, {}, False),
#             (INTENT_OTHER_REQUEST, {}, True),
#             ("some_unknown_intent", {}, True),
#         ]
#         for intent, entities, staff_status in test_cases:
#             response = await generate_response_text(intent, entities, staff_status)
#             print(f"Intent: {intent}, Staff: {staff_status} -> Response: {response}")

#     asyncio.run(test_responses())