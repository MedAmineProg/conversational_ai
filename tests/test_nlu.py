# tests/test_nlu.py (create this file and directory)
from server.nlu.intent_classifier import classify_intent_and_extract_entities, INTENT_LEAVE_MESSAGE, INTENT_ASK_HOURS

def test_classify_leave_message_with_name():
    text = "I want to leave a message for John Doe"
    intent, entities, confidence = classify_intent_and_extract_entities(text)
    assert intent == INTENT_LEAVE_MESSAGE
    assert entities.get('name') == "John Doe"
    assert confidence == 1.0

def test_classify_ask_hours():
    text = "What are your opening times?"
    intent, entities, confidence = classify_intent_and_extract_entities(text)
    assert intent == INTENT_ASK_HOURS
    assert not entities # No entities expected
    assert confidence == 1.0