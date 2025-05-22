import re
from typing import Tuple, Dict, Any, Optional

# --- Intent Definitions (keeping them as is for this example) ---
INTENT_LEAVE_MESSAGE = "leave_message"
INTENT_ASK_HOURS = "ask_hours"
INTENT_SPEAK_TO_AGENT = "speak_to_agent"
INTENT_GREETING = "greeting"
INTENT_GOODBYE = "goodbye"
INTENT_THANK_YOU = "thank_you"
INTENT_CONFIRM = "confirm"  # New: For contextual 'yes'
INTENT_DENY = "deny"      # New: For contextual 'no'
INTENT_OTHER_REQUEST = "other_request"
INTENT_GENERAL_INQUIRY = "general_inquiry"
INTENT_PRODUCT_INQUIRY = "product_inquiry"

# --- Keyword Definitions (expanded for confirm/deny) ---
INTENT_KEYWORDS = {
    INTENT_LEAVE_MESSAGE: [
        r"leave a message", r"take a message", r"record a message", r"tell them", r"let them know",
        r"can i leave", r"message for", r"give a message"
    ],
    INTENT_ASK_HOURS: [
        r"what time are you open", r"when are you open", r"hours of operation", r"business hours", r"opening times",
        r"are you open now", r"what are your hours", r"when do you close", r"when do you open"
    ],
    INTENT_SPEAK_TO_AGENT: [
        r"speak to someone", r"talk to an agent", r"human", r"representative", r"customer service", r"connect me",
        r"operator", r"speak to a person", r"get a human on the line"
    ],
    INTENT_GREETING: [
        r"hello", r"hi", r"hey", r"good morning", r"good afternoon", r"good evening", r"howdy"
    ],
    INTENT_GOODBYE: [
        r"bye", r"goodbye", r"see you later", r"farewell", r"talk to you later", r"ttyl", r"have a good day"
    ],
    INTENT_THANK_YOU: [
        r"thank you", r"thanks", r"much appreciated", r"thanks a lot", r"i appreciate it"
    ],
    INTENT_CONFIRM: [
        r"^yes$", r"^yep$", r"^yeah$", r"^sure$", r"^ok$", r"^alright$", r"^affirmative$", r"please do"
    ],
    INTENT_DENY: [
        r"^no$", r"^nope$", r"^nah$", r"^negative$", r"don't"
    ],
    INTENT_GENERAL_INQUIRY: [
        r"tell me about", r"what can you tell me", r"information on", r"general question",
        r"i have a question", r"curious about", r"services", r"what do you offer"
    ],
    INTENT_PRODUCT_INQUIRY: [
        r"product information", r"about product", r"do you have product", r"product details",
        r"support for product", r"product [A-Za-z0-9_]+ support", # e.g., product X support
        r"product [A-Za-z0-9_]+", # e.g., product X
        r"item [A-Za-z0-9_]+"
    ]
}

NAME_PATTERNS = [
    r"(?:message for|for|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
    r"(?:tell|ask)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+that"
]

def extract_entities(text: str) -> Dict[str, Any]:
    entities = {}
    for pattern in NAME_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match and match.group(1):
            entities['name'] = match.group(1).strip()
            break
    return entities

# Modified function to accept previous_intent (conceptual)
def classify_intent_and_extract_entities(
    text: str, 
    previous_intent: Optional[str] = None
) -> Tuple[str, Dict[str, Any], float]:
    text_lower = text.lower()
    intent_to_return = INTENT_OTHER_REQUEST
    confidence_to_return = 0.5
    
    # 1. Check for highly contextual intents first (like confirm/deny)
    # This is a very basic way to handle context.
    if previous_intent == INTENT_SPEAK_TO_AGENT: # Example: If agent was asked for previously
        for keyword_pattern in INTENT_KEYWORDS.get(INTENT_CONFIRM, []):
            if re.search(keyword_pattern, text_lower):
                # If user says 'yes' after being asked if they want to leave a message
                # (because agent was unavailable), this 'yes' could map to 'leave_message'
                # This logic would be in your dialog manager or reply_generator
                return INTENT_CONFIRM, {}, 1.0 
        for keyword_pattern in INTENT_KEYWORDS.get(INTENT_DENY, []):
            if re.search(keyword_pattern, text_lower):
                return INTENT_DENY, {}, 1.0

    # 2. Standard keyword matching
    for intent, keywords in INTENT_KEYWORDS.items():
        # Skip confirm/deny here if not in a specific context, or handle them generally
        if intent in [INTENT_CONFIRM, INTENT_DENY] and not previous_intent: # Basic check
            continue
            
        for keyword_pattern in keywords:
            if re.search(keyword_pattern, text_lower):
                intent_to_return = intent
                confidence_to_return = 1.0 # Assuming high confidence for keyword match
                break
        # Ensure we break out if a non-contextual, non-other_request intent is found
        if intent_to_return != INTENT_OTHER_REQUEST and intent_to_return not in [INTENT_CONFIRM, INTENT_DENY]:
            break
    
    entities = extract_entities(text)
    return intent_to_return, entities, confidence_to_return

# Example usage:
if __name__ == "__main__":
    # Scenario:
    # 1. User: "I want to speak to an agent."
    #    NLU: (INTENT_SPEAK_TO_AGENT, ..., ...)
    #    System: "Agents are busy. Would you like to leave a message?" (Sets a context/previous_intent)
    # 2. User: "Yes"
    #    NLU: classify_intent_and_extract_entities("Yes", previous_intent=INTENT_SPEAK_TO_AGENT)
    #    Expected: (INTENT_CONFIRM, ..., ...)
    #    System: (Interprets INTENT_CONFIRM in context of 'leave_message' prompt -> proceeds to take message)

    print("--- Standard Intent ---") # Corrected print
    intent, entities, confidence = classify_intent_and_extract_entities("Hello there")
    print(f"Phrase: 'Hello there' -> Intent: {intent}, Entities: {entities} (Confidence: {confidence})")

    intent, entities, confidence = classify_intent_and_extract_entities("I want to speak to an agent")
    print(f"Phrase: 'I want to speak to an agent' -> Intent: {intent}, Entities: {entities} (Confidence: {confidence})")
    # Simulate that the system has now set a context that it asked a yes/no question
    # related to the INTENT_SPEAK_TO_AGENT flow.
    previous_context_intent = INTENT_SPEAK_TO_AGENT 

    print("--- Contextual Follow-up ---") # Corrected print
    intent, entities, confidence = classify_intent_and_extract_entities("Yes", previous_intent=previous_context_intent)
    print(f"Phrase: 'Yes' (Context: {previous_context_intent}) -> Intent: {intent}, Entities: {entities} (Confidence: {confidence})")
    
    intent, entities, confidence = classify_intent_and_extract_entities("No thanks", previous_intent=previous_context_intent)
    print(f"Phrase: 'No thanks' (Context: {previous_context_intent}) -> Intent: {intent}, Entities: {entities} (Confidence: {confidence})")

    intent, entities, confidence = classify_intent_and_extract_entities("Sure, that would be great", previous_intent=previous_context_intent)
    print(f"Phrase: 'Sure, that would be great' (Context: {previous_context_intent}) -> Intent: {intent}, Entities: {entities} (Confidence: {confidence})")