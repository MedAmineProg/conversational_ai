import re
from typing import Tuple, Dict, Any, Optional

# Define intents
INTENT_LEAVE_MESSAGE = "leave_message"
INTENT_ASK_HOURS = "ask_hours"
INTENT_SPEAK_TO_AGENT = "speak_to_agent"
INTENT_OTHER_REQUEST = "other_request"  # Default/fallback intent

# Define keywords and patterns for each intent
INTENT_KEYWORDS = {
    INTENT_LEAVE_MESSAGE: [
        r"leave a message", r"take a message", r"record a message", r"tell them", r"let them know"
    ],
    INTENT_ASK_HOURS: [
        r"what time are you open", r"when are you open", r"hours of operation", r"business hours", r"opening times"
    ],
    INTENT_SPEAK_TO_AGENT: [
        r"speak to someone", r"talk to an agent", r"human", r"representative", r"customer service", r"connect me"
    ]
}

# Simple regex for name extraction (example: "message for John Doe")
# This is very basic and can be expanded significantly.
NAME_PATTERNS = [
    r"(?:message for|for|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", # Matches "for John", "message for John Doe"
    r"(?:tell|ask)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+that"
]

def extract_entities(text: str) -> Dict[str, Any]:
    """
    Extracts basic entities from the text.
    Currently focuses on extracting names.
    """
    entities = {}
    # Extract names
    for pattern in NAME_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE) # Use text directly, not text_lower for case in names
        if match and match.group(1):
            entities['name'] = match.group(1).strip()
            break  # Take the first name match
    return entities

def classify_intent_and_extract_entities(text: str) -> Tuple[str, Dict[str, Any], float]:
    """
    Classifies the intent of the given text and extracts entities.
    Returns a tuple of (intent_name, entities_dict, confidence_score).
    Confidence is 1.0 for a keyword match, 0.5 for fallback.
    """
    text_lower = text.lower()
    intent_to_return = INTENT_OTHER_REQUEST
    confidence_to_return = 0.5

    for intent, keywords in INTENT_KEYWORDS.items():
        for keyword_pattern in keywords:
            if re.search(keyword_pattern, text_lower):
                intent_to_return = intent
                confidence_to_return = 1.0
                break
        if intent_to_return != INTENT_OTHER_REQUEST:
            break
    
    entities = extract_entities(text) # Extract entities regardless of intent for now

    return intent_to_return, entities, confidence_to_return

# Example usage (for testing this module directly):
if __name__ == "__main__":
    test_phrases = [
        "I'd like to leave a message for Sarah.",
        "Tell John Doe I will be late.",
        "What are your hours today?",
        "Can I speak to an agent please?",
        "I want to buy a new phone.",
        "Take a message for Michael Smith then."
    ]

    for phrase in test_phrases:
        intent, entities, confidence = classify_intent_and_extract_entities(phrase)
        print(f"Phrase: '{phrase}' -> Intent: {intent}, Entities: {entities} (Confidence: {confidence})")