#!/usr/bin/env python3
"""
Enhanced Rule-Based Classifier with Comprehensive Intent Patterns
Specifically designed for call assistant evaluation with all required intents.
"""

import re
import time
from typing import Dict, List, Any, Tuple

class EnhancedRuleBasedClassifier:
    """
    Enhanced rule-based classifier with comprehensive patterns for all evaluation intents
    """
    
    def __init__(self):
        # Comprehensive keyword patterns with weights for all evaluation intents
        self.intent_patterns = {
            "billing_inquiry": {
                "primary": ["bill", "billing", "invoice", "charge", "payment", "cost", "fee", "refund"],
                "secondary": ["owe", "account balance", "statement", "receipt", "dispute", "overcharge", "credit"],
                "weight": 1.2
            },
            "technical_support": {
                "primary": ["technical", "tech", "error", "bug", "not working", "broken", "login", "password"],
                "secondary": ["help with", "fix", "repair", "troubleshoot", "setup", "install", "crash", "freeze"],
                "weight": 1.1
            },
            "account_management": {
                "primary": ["account", "profile", "update", "change", "address", "phone", "email", "delete"],
                "secondary": ["modify", "edit", "personal info", "contact info", "settings", "preferences"],
                "weight": 1.1
            },
            "service_inquiry": {
                "primary": ["service", "services", "offer", "delivery", "track", "order", "hours", "available"],
                "secondary": ["business hours", "what do you", "how long", "when", "where", "location"],
                "weight": 1.0
            },
            "complaint": {
                "primary": ["complaint", "complain", "problem", "issue", "disappointed", "unsatisfied", "terrible"],
                "secondary": ["awful", "bad", "wrong", "upset", "angry", "frustrated", "unacceptable", "horrible"],
                "weight": 1.3
            },
            "cancellation": {
                "primary": ["cancel", "cancellation", "stop", "end", "terminate", "quit"],
                "secondary": ["unsubscribe", "discontinue", "remove", "delete service", "close account"],
                "weight": 1.2
            },
            "transfer_request": {
                "primary": ["transfer", "speak to", "talk to", "manager", "supervisor", "human", "agent"],
                "secondary": ["connect me", "route", "direct", "forward", "someone else", "representative"],
                "weight": 1.1
            },
            "general_inquiry": {
                "primary": ["hello", "hi", "help", "question", "information", "about", "company"],
                "secondary": ["what", "how", "when", "where", "why", "tell me", "explain", "thanks", "goodbye"],
                "weight": 0.8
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
        """Enhanced classification with weighted pattern matching."""
        start_time = time.time()
        text_clean = text.lower().strip()
        intent_scores = {}
        
        # Calculate scores for each intent
        for intent, patterns in self.compiled_patterns.items():
            score = 0.0
            
            # Primary pattern matches (higher score)
            primary_matches = len(patterns['primary'].findall(text_clean))
            score += primary_matches * 2.0
            
            # Secondary pattern matches (lower score)
            secondary_matches = len(patterns['secondary'].findall(text_clean))
            score += secondary_matches * 1.0
            
            # Apply intent weight
            score *= patterns['weight']
            
            if score > 0:
                intent_scores[intent] = score
        
        # Determine best intent
        if intent_scores:
            best_intent = max(intent_scores, key=intent_scores.get)
            max_score = intent_scores[best_intent]
            
            # Calculate confidence based on score and text length
            text_length_factor = min(len(text.split()) / 10.0, 1.0)  # Normalize by text length
            confidence = min(max_score * text_length_factor * 0.3, 1.0)  # Scale to 0-1
            
            # Boost confidence for strong matches
            if max_score >= 3.0:
                confidence = min(confidence * 1.5, 1.0)
            
        else:
            # No patterns matched
            best_intent = "unknown"
            confidence = 0.1
        
        inference_time = (time.time() - start_time) * 1000
        
        return {
            'intent': best_intent,
            'confidence': confidence,
            'entities': {},  # Rule-based doesn't extract entities in this implementation
            'inference_time_ms': inference_time,
            'method': 'enhanced_rule_based',
            'intent_scores': intent_scores
        }
    
    def get_supported_intents(self) -> List[str]:
        """Get list of supported intents"""
        return list(self.intent_patterns.keys()) + ['unknown']
    
    def add_pattern(self, intent: str, primary_keywords: List[str], secondary_keywords: List[str] = None, weight: float = 1.0):
        """Add new patterns for an intent"""
        if secondary_keywords is None:
            secondary_keywords = []
            
        self.intent_patterns[intent] = {
            'primary': primary_keywords,
            'secondary': secondary_keywords,
            'weight': weight
        }
        
        # Recompile patterns
        primary_pattern = '|'.join(re.escape(p) for p in primary_keywords)
        secondary_pattern = '|'.join(re.escape(p) for p in secondary_keywords) if secondary_keywords else ''
        
        self.compiled_patterns[intent] = {
            'primary': re.compile(r'\b(' + primary_pattern + r')\b', re.IGNORECASE),
            'secondary': re.compile(r'\b(' + secondary_pattern + r')\b', re.IGNORECASE) if secondary_pattern else re.compile(r'(?!)'),  # Never matches
            'weight': weight
        }

def test_classifier():
    """Test the enhanced classifier with sample inputs"""
    classifier = EnhancedRuleBasedClassifier()
    
    test_cases = [
        "I want to check my bill",
        "What are the charges on my account?", 
        "My service is not working",
        "I can't log into my account",
        "I want to update my profile",
        "What services do you offer?",
        "I'm very unhappy with the service",
        "I want to cancel my order",
        "Can I speak to a manager?",
        "Hello, I have a question"
    ]
    
    print("Testing Enhanced Rule-Based Classifier:")
    print("=" * 50)
    
    for text in test_cases:
        result = classifier.classify_intent(text)
        print(f"Text: '{text}'")
        print(f"Intent: {result['intent']} (confidence: {result['confidence']:.3f})")
        print(f"Scores: {result['intent_scores']}")
        print()

if __name__ == "__main__":
    test_classifier()