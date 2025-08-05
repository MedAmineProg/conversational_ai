# server/core/reply_generator.py

# Define intents (can be imported from nlu.intent_classifier if kept consistent)
INTENT_LEAVE_MESSAGE = "leave_message"
INTENT_ASK_HOURS = "ask_hours"
INTENT_SPEAK_TO_AGENT = "speak_to_agent"
INTENT_OTHER_REQUEST = "other_request"
INTENT_GREETING = "greeting" # New intent
INTENT_GOODBYE = "goodbye"   # New intent
INTENT_THANK_YOU = "thank_you" # New intent
INTENT_GENERAL_INQUIRY = "general_inquiry" # For knowledge base
INTENT_PRODUCT_INQUIRY = "product_inquiry" # For knowledge base
INTENT_UNCLEAR_REQUEST = "unclear_request" # For poor audio quality or unclear speech
INTENT_COMPLAINT = "complaint" # For customer complaints
INTENT_APPOINTMENT = "appointment" # For scheduling appointments
INTENT_PRICING = "pricing" # For pricing inquiries
INTENT_LOCATION = "location" # For location/address inquiries

# Import database components
import sys
import os

# Adjust the path to include the project root directory if reply_generator.py is in a subdirectory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from database.db_setup import get_session, KnowledgeBase # Assuming db_setup.py is in a 'database' directory at project root
from sqlalchemy import or_

# Response templates or logic based on intent
# These can be simple strings, or more complex functions that might use entities later
RESPONSE_TEMPLATES = {
    INTENT_LEAVE_MESSAGE: "Okay, I can take a message for you. Please tell me who the message is for and what you'd like to say.",
    INTENT_ASK_HOURS: "Our business hours are Monday to Friday, 9 AM to 5 PM. We are closed on weekends and public holidays.",
    INTENT_SPEAK_TO_AGENT: "Sure, let me try to connect you to an available agent. Please hold for a moment.",
    INTENT_OTHER_REQUEST: "I'm not sure how to help with that. Could you please rephrase your request, or would you like to speak to an agent?",
    INTENT_GREETING: "Hello! How can I help you today?", # Response for greeting
    INTENT_GOODBYE: "Goodbye! Have a great day.",      # Response for goodbye
    INTENT_THANK_YOU: "You're welcome!",                 # Response for thank_you
    INTENT_GENERAL_INQUIRY: "I'll check our information for that. One moment...", # Placeholder
    INTENT_PRODUCT_INQUIRY: "Let me see what I can find about that product...",  # Placeholder
    INTENT_UNCLEAR_REQUEST: "I'm sorry, I didn't quite catch that. Could you please speak a bit louder and slower? Or would you like me to connect you to an agent?",  # For unclear speech
    INTENT_COMPLAINT: "I understand you're having an issue. Let me help you with that or connect you to someone who can assist you better. Can you tell me more about the problem?",  # For complaints
    INTENT_APPOINTMENT: "I can help you with scheduling. Let me check our availability or connect you to someone who can book an appointment for you.",  # For appointments
    INTENT_PRICING: "I can help you with pricing information. Let me look that up for you or connect you to someone who can provide detailed pricing.",  # For pricing
    INTENT_LOCATION: "I can help you with our location and address information. Let me get that for you."  # For location inquiries
}

# Add new contextual intents if you define them
INTENT_CONFIRM = "confirm_action"
INTENT_DENY = "deny_action"

# Update RESPONSE_TEMPLATES for these if they have simple default responses
# RESPONSE_TEMPLATES[INTENT_CONFIRM] = "Okay, proceeding."
# RESPONSE_TEMPLATES[INTENT_DENY] = "Okay, cancelling that."

async def query_knowledge_base(query_text: str) -> str:
    """Queries the KnowledgeBase table for answers based on keywords in the query_text."""
    session = get_session()
    try:
        # Simple keyword matching (can be improved with more sophisticated NLP)
        keywords = [f"%{keyword.strip()}%" for keyword in query_text.lower().split() if len(keyword.strip()) > 2] # Basic tokenization
        
        if not keywords:
            return None

        # Search in topic and question_keywords
        # This creates a list of LIKE conditions for each keyword against 'topic' and 'question_keywords'
        conditions = []
        for keyword in keywords:
            conditions.append(KnowledgeBase.topic.ilike(keyword))
            conditions.append(KnowledgeBase.question_keywords.ilike(keyword))

        # Combine conditions with OR
        result = session.query(KnowledgeBase).filter(or_(*conditions)).first()
        
        if result:
            return result.answer
        return None
    except Exception as e:
        print(f"Error querying knowledge base: {e}")
        return None
    finally:
        session.close()

async def generate_response_text(intent: str, user_text: str = "", entities: dict = None, staff_available: bool = True, previous_intent: str = None) -> str:
    """
    Generates a text response based on the intent, user_text, entities, and staff availability.
    
    Args:
        intent (str): The classified intent from NLU.
        user_text (str, optional): The original transcribed text from the user. Used for KB query.
        entities (dict, optional): Extracted entities from NLU. Defaults to None.
        staff_available (bool, optional): Whether staff/agent is available. Defaults to True.

    Returns:
        str: The generated text response.
    """
    print(f"Reply Generator: Received intent='{intent}', user_text='{user_text}', staff_available={staff_available}")
    
    # Handle intents that should query the knowledge base
    if intent in [INTENT_GENERAL_INQUIRY, INTENT_PRODUCT_INQUIRY]:
        if user_text:
            kb_response = await query_knowledge_base(user_text)
            if kb_response:
                return kb_response
        # Fallback if no KB entry found or no user_text provided for query
        return RESPONSE_TEMPLATES.get(intent, RESPONSE_TEMPLATES[INTENT_OTHER_REQUEST])

    # Example of using staff_available for a specific intent
    if intent == INTENT_SPEAK_TO_AGENT:
        if staff_available:
            return RESPONSE_TEMPLATES[INTENT_SPEAK_TO_AGENT]
        else:
            return "All our agents are currently busy. You can leave a message, or try calling back later. Would you like to leave a message?"

    if intent == INTENT_CONFIRM and previous_intent == INTENT_SPEAK_TO_AGENT:
         # This is a confirmation to a previous offer to leave a message when staff was busy
         return RESPONSE_TEMPLATES[INTENT_LEAVE_MESSAGE] # Or a more specific confirmation
    elif intent == INTENT_DENY and previous_intent == INTENT_SPEAK_TO_AGENT:
         return "Okay, I won't take a message right now. Is there anything else?"

    # Default response based on intent
    response = RESPONSE_TEMPLATES.get(intent, "") # Initialize response

    if not response: # If intent not in templates, try knowledge base as a fallback for OTHER_REQUEST
        if intent == INTENT_OTHER_REQUEST and user_text:
            kb_response = await query_knowledge_base(user_text)
            if kb_response:
                return kb_response
        return RESPONSE_TEMPLATES[INTENT_OTHER_REQUEST] # Fallback to default 'other_request' if KB fails
    
    # Use entities to customize responses
    if entities:
        if intent == INTENT_LEAVE_MESSAGE:
            if 'name' in entities and entities['name']:
                response = f"Okay, I can take a message for {entities['name']}. What would you like to say?"
            # You could add more logic here if other entities are relevant for this intent
    
    print(f"Reply Generator: Generated response='{response}'")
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