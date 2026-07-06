"""
Weighted keyword/pattern intent classifier — the fast, free first tier of the
hybrid NLU cascade. Originally prototyped in scripts-utils/evaluation/ during
the Aug 2025 evaluation work; moved here so it's actually reachable from the
running server instead of only from offline benchmark scripts.
"""

import re
from typing import Any, Dict


class ImprovedRuleBasedClassifier:
    """Enhanced rule-based classifier with weighted pattern matching."""

    def __init__(self):
        # Enhanced keyword patterns with weights
        self.intent_patterns = {
            "greeting": {
                "primary": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"],
                "secondary": ["greetings", "howdy", "what's up", "how are you", "morning", "afternoon"],
                "weight": 1.0
            },
            "goodbye": {
                "primary": ["goodbye", "bye", "farewell", "see you", "take care"],
                "secondary": ["later", "peace", "thanks bye", "have a good", "talk to you"],
                "weight": 1.0
            },
            "agent_availability": {
                "primary": ["speak to", "talk to", "agent", "representative", "human", "person"],
                "secondary": ["someone", "connect me", "transfer me", "real person", "customer service"],
                "weight": 1.2  # Higher weight for important intent
            },
            "appointment_booking": {
                "primary": ["appointment", "schedule", "book", "meeting", "reservation"],
                "secondary": ["visit", "consultation", "session", "time slot", "available"],
                "weight": 1.1
            },
            "message_taking": {
                "primary": ["message", "voicemail", "tell them", "let them know"],
                "secondary": ["pass along", "relay", "inform", "callback", "call back"],
                "weight": 1.0
            },
            "information_request": {
                "primary": ["hours", "open", "address", "location", "price", "cost", "information"],
                "secondary": ["question", "help", "explain", "tell me", "what", "how", "when", "where"],
                "weight": 0.8  # Lower weight as it's often a fallback
            },
            "complaint": {
                "primary": ["complaint", "problem", "issue", "disappointed", "unsatisfied", "terrible"],
                "secondary": ["awful", "bad", "wrong", "upset", "angry", "frustrated", "unacceptable"],
                "weight": 1.3  # High weight for complaints
            },
            "transfer_request": {
                "primary": ["transfer", "connect", "department", "billing", "sales", "support"],
                "secondary": ["route", "direct", "forward", "manager", "supervisor"],
                "weight": 1.1
            },
            "technical_support": {
                "primary": ["technical", "tech", "error", "bug", "not working", "broken"],
                "secondary": ["help with", "fix", "repair", "troubleshoot", "setup", "install"],
                "weight": 1.1
            },
            "emergency": {
                "primary": ["emergency", "urgent", "immediate", "critical", "help now"],
                "secondary": ["asap", "right now", "can't wait", "priority", "crisis"],
                "weight": 2.0  # Highest weight for emergencies
            }
        }

        # Compile regex patterns for faster matching
        self.compiled_patterns = {}
        for intent, patterns in self.intent_patterns.items():
            primary_pattern = '|'.join(re.escape(p) for p in patterns['primary'])
            secondary_pattern = '|'.join(re.escape(p) for p in patterns['secondary'])
            self.compiled_patterns[intent] = {
                'primary': re.compile(r'\b(' + primary_pattern + r')\b', re.IGNORECASE),
                'secondary': re.compile(r'\b(' + secondary_pattern + r')\b', re.IGNORECASE),
                'weight': patterns['weight']
            }

    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Weighted pattern-matching classification."""
        text_clean = text.lower().strip()
        intent_scores = {}

        for intent, patterns in self.compiled_patterns.items():
            score = 0.0

            primary_matches = len(patterns['primary'].findall(text_clean))
            score += primary_matches * 2.0

            secondary_matches = len(patterns['secondary'].findall(text_clean))
            score += secondary_matches * 1.0

            score *= patterns['weight']

            if len(text_clean.split()) < 3 and score > 0:
                score *= 0.8

            for primary_phrase in self.intent_patterns[intent]['primary']:
                if primary_phrase in text_clean:
                    score += 0.5

            if score > 0:
                intent_scores[intent] = score

        if intent_scores:
            best_intent = max(intent_scores, key=intent_scores.get)
            max_score = intent_scores[best_intent]

            total_score = sum(intent_scores.values())
            confidence = min(max_score / total_score, 1.0) if total_score > 0 else 0.1

            if max_score > 2.0:
                confidence = min(confidence * 1.2, 0.95)
        else:
            best_intent = "information_request"
            confidence = 0.3
            intent_scores = {"information_request": 0.3}

        return {
            'intent': best_intent,
            'confidence': confidence,
            'entities': {},
            'all_scores': intent_scores,
            'reasoning': f"Matched patterns for {best_intent} with score {intent_scores.get(best_intent, 0):.2f}"
        }

    def classify_intent_and_extract_entities(self, text: str) -> tuple:
        """Compatibility method for the classifier-manager interface."""
        result = self.classify_intent(text)
        return result['intent'], result['entities'], result['confidence']
