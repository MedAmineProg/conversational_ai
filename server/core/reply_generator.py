# server/core/reply_generator.py

# Define intents (can be imported from nlu.intent_classifier if kept consistent)
INTENT_LEAVE_MESSAGE = "leave_message"
INTENT_ASK_HOURS = "ask_hours"
INTENT_SPEAK_TO_AGENT = "speak_to_agent"
INTENT_OTHER_REQUEST = "other_request"

# Response templates or logic based on intent
# These can be simple strings, or more complex functions that might use entities later
RESPONSE_TEMPLATES = {
    INTENT_LEAVE_MESSAGE: "Okay, I can take a message for you. Please tell me who the message is for and what you'd like to say.",
    INTENT_ASK_HOURS: "Our business hours are Monday to Friday, 9 AM to 5 PM. We are closed on weekends and public holidays.",
    INTENT_SPEAK_TO_AGENT: "Sure, let me try to connect you to an available agent. Please hold for a moment.",
    INTENT_OTHER_REQUEST: "I'm not sure how to help with that. Could you please rephrase your request, or would you like to speak to an agent?"
}

async def generate_response_text(intent: str, entities: dict = None, staff_available: bool = True) -> str:
    """
    Generates a text response based on the intent, entities, and staff availability.
    
    Args:
        intent (str): The classified intent from NLU.
        entities (dict, optional): Extracted entities from NLU. Defaults to None.
        staff_available (bool, optional): Whether staff/agent is available. Defaults to True.

    Returns:
        str: The generated text response.
    """
    print(f"Reply Generator: Received intent='{intent}', staff_available={staff_available}")
    
    # Example of using staff_available for a specific intent
    if intent == INTENT_SPEAK_TO_AGENT:
        if staff_available:
            return RESPONSE_TEMPLATES[INTENT_SPEAK_TO_AGENT]
        else:
            return "All our agents are currently busy. You can leave a message, or try calling back later. Would you like to leave a message?"

    # Default response based on intent
    response = RESPONSE_TEMPLATES.get(intent, RESPONSE_TEMPLATES[INTENT_OTHER_REQUEST])
    
    # Placeholder for using entities in the future
    # if entities:
    #     if 'name' in entities and intent == INTENT_LEAVE_MESSAGE:
    #         response = f"Okay, I can take a message for {entities['name']}. What would you like to say?"
            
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