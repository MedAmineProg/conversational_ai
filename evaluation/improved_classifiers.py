import os
import sys
import re
import time
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.intent_mapper import IntentMapper
from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier

class ImprovedRuleBasedClassifier:
    """
    Enhanced rule-based classifier with better pattern matching,
    confidence scoring, and intent mapping.
    """
    
    def __init__(self):
        self.intent_mapper = IntentMapper()
        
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
        """Enhanced classification with weighted pattern matching."""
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
            
            # Length penalty for very short texts
            if len(text_clean.split()) < 3 and score > 0:
                score *= 0.8
            
            # Bonus for exact phrase matches
            for primary_phrase in self.intent_patterns[intent]['primary']:
                if primary_phrase in text_clean:
                    score += 0.5
            
            if score > 0:
                intent_scores[intent] = score
        
        # Determine best intent and confidence
        if intent_scores:
            best_intent = max(intent_scores, key=intent_scores.get)
            max_score = intent_scores[best_intent]
            
            # Calculate confidence based on score and competition
            total_score = sum(intent_scores.values())
            confidence = min(max_score / total_score, 1.0) if total_score > 0 else 0.1
            
            # Boost confidence for clear winners
            if max_score > 2.0:
                confidence = min(confidence * 1.2, 0.95)
            
        else:
            # Default to information request for unmatched queries
            best_intent = "information_request"
            confidence = 0.3
            intent_scores = {"information_request": 0.3}
        
        return {
            'intent': best_intent,
            'confidence': confidence,
            'entities': [],
            'all_scores': intent_scores,
            'reasoning': f"Matched patterns for {best_intent} with score {intent_scores.get(best_intent, 0):.2f}"
        }
    
    def classify_intent_and_extract_entities(self, text: str) -> tuple:
        """Compatibility method for enhanced classifier interface."""
        result = self.classify_intent(text)
        return result['intent'], result['entities'], result['confidence']
    
    def classify_intent_simple(self, text: str) -> tuple:
        """Simple classification method that returns (intent, confidence) tuple."""
        result = self.classify_intent(text)
        return result['intent'], result['confidence']

class HybridNLUClassifier:
    """
    Hybrid classifier that combines rule-based and ML-based approaches
    for optimal accuracy and speed.
    """
    
    def __init__(self):
        self.rule_classifier = ImprovedRuleBasedClassifier()
        self.ml_classifier = None
        self.intent_mapper = IntentMapper()
        
        # Try to load ML classifier
        try:
            self.ml_classifier = EnhancedIntentClassifier()
            print("✅ Hybrid classifier: Both rule-based and ML models loaded")
        except Exception as e:
            print(f"⚠️  Hybrid classifier: Only rule-based model loaded ({str(e)})")
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Hybrid classification using both approaches."""
        # Get rule-based prediction
        rule_result = self.rule_classifier.classify_intent(text)
        
        # If ML classifier is available and rule confidence is low, use ML
        if (self.ml_classifier and 
            rule_result['confidence'] < 0.7 and 
            len(text.split()) > 2):  # Only use ML for longer texts
            
            try:
                # Get ML prediction
                ml_intent, ml_entities, ml_confidence = self.ml_classifier.classify_intent_and_extract_entities(text)
                
                # Map ML intent to benchmark intent
                mapped_ml_intent = self.intent_mapper.map_to_benchmark(ml_intent)
                
                # Combine predictions based on confidence
                if ml_confidence > rule_result['confidence'] * 1.2:  # ML needs to be significantly better
                    return {
                        'intent': mapped_ml_intent,
                        'confidence': ml_confidence * 0.9,  # Slight penalty for ML
                        'entities': ml_entities,
                        'method': 'ml',
                        'rule_backup': rule_result['intent']
                    }
                else:
                    # Use rule-based but include ML as backup
                    return {
                        'intent': rule_result['intent'],
                        'confidence': rule_result['confidence'],
                        'entities': rule_result['entities'],
                        'method': 'rule',
                        'ml_backup': mapped_ml_intent
                    }
            except Exception as e:
                print(f"⚠️  ML classification failed: {str(e)}")
                # Fall back to rule-based
                pass
        
        # Use rule-based result
        return {
            'intent': rule_result['intent'],
            'confidence': rule_result['confidence'],
            'entities': rule_result['entities'],
            'method': 'rule',
            'reasoning': rule_result.get('reasoning', '')
        }
    
    def classify_intent_and_extract_entities(self, text: str) -> tuple:
        """Compatibility method."""
        result = self.classify_intent(text)
        return result['intent'], result['entities'], result['confidence']

class LLMIntentClassifier:
    """
    LLM-based intent classifier using the real LLM infrastructure.
    Integrates with the CloudLLMManager for actual LLM API calls.
    """
    
    def __init__(self, api_key: Optional[str] = None, rate_limit_delay: float = 2.0):
        self.intent_mapper = IntentMapper()
        self.fallback_classifier = ImprovedRuleBasedClassifier()
        self.rate_limit_delay = rate_limit_delay  # Delay between API calls in seconds
        self.last_api_call_time = 0
        
        # Try to import and initialize the real LLM manager
        try:
            import sys
            import os
            # Add server path to import the LLM manager
            server_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'server')
            if server_path not in sys.path:
                sys.path.append(server_path)
            
            from core.llm_manager import llm_manager, QueryComplexity
            self.llm_manager = llm_manager
            self.QueryComplexity = QueryComplexity
            
            # Check if LLM manager has providers
            if len(self.llm_manager.providers) > 0:
                self.available = True
                print(f"✅ LLM Classifier: Connected to {len(self.llm_manager.providers)} LLM providers (rate limit: {rate_limit_delay}s)")
            else:
                self.available = False
                print("⚠️  LLM Classifier: No LLM providers available, using simulated responses")
                
        except Exception as e:
            self.available = False
            print(f"⚠️  LLM Classifier: Could not connect to LLM manager ({e}), using simulated responses")
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Classify intent using real LLM or fallback to simulation."""
        if self.available:
            try:
                # Use real LLM for classification
                return self._classify_with_real_llm(text)
            except Exception as e:
                print(f"⚠️  LLM classification failed: {e}, falling back to simulation")
                # Fall through to simulation
        
        # Use enhanced rule-based logic as LLM simulation
        result = self.fallback_classifier.classify_intent(text)
        
        # Simulate LLM-like confidence adjustment
        confidence = result['confidence']
        
        # LLM would be better at understanding context and nuance
        if len(text.split()) > 5:  # Longer texts get confidence boost
            confidence = min(confidence * 1.3, 0.95)
        
        # Simulate better handling of ambiguous cases
        if 'help' in text.lower() and 'appointment' in text.lower():
            result['intent'] = 'appointment_booking'
            confidence = 0.85
        elif 'hello' in text.lower() and ('help' in text.lower() or 'need' in text.lower()):
            result['intent'] = 'agent_availability'
            confidence = 0.80
        
        return {
             'intent': result['intent'],
             'confidence': confidence,
             'entities': result['entities'],
             'method': 'llm_simulated',
             'reasoning': f"Simulated LLM analysis: {result.get('reasoning', '')}"
         }
    
    def _classify_with_real_llm(self, text: str) -> Dict[str, Any]:
        """Use real LLM to classify intent."""
        import asyncio
        import json
        import time
        
        # Implement rate limiting
        current_time = time.time()
        time_since_last_call = current_time - self.last_api_call_time
        if time_since_last_call < self.rate_limit_delay:
            sleep_time = self.rate_limit_delay - time_since_last_call
            print(f"⏱️  Rate limiting: Waiting {sleep_time:.1f}s before next LLM call")
            time.sleep(sleep_time)
        
        self.last_api_call_time = time.time()
        
        # Define available intents for classification
        available_intents = [
            'greeting', 'goodbye', 'thank_you', 'leave_message', 'ask_hours',
            'speak_to_agent', 'confirm', 'deny', 'general_inquiry', 'product_inquiry',
            'complaint', 'appointment', 'pricing', 'location', 'emergency',
            'technical_support', 'agent_availability', 'appointment_booking',
            'message_taking', 'information_request', 'transfer_request', 'unclear_request'
        ]
        
        # Create classification prompt
        prompt = f"""You are an expert intent classifier for a call assistant system. Classify the following user message into one of the predefined intents.

User Message: "{text}"

Available Intents:
{', '.join(available_intents)}

Instructions:
1. Analyze the user's message carefully
2. Choose the most appropriate intent from the list above
3. Provide a confidence score between 0.0 and 1.0
4. If unclear, use 'unclear_request'

Respond in this exact JSON format:
{{
    "intent": "selected_intent",
    "confidence": 0.95,
    "reasoning": "Brief explanation"
}}

Response:"""
        
        try:
            # Run async LLM call in sync context
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            response = loop.run_until_complete(
                self.llm_manager.generate_response(
                    prompt=prompt,
                    complexity=self.QueryComplexity.SIMPLE
                )
            )
            loop.close()
            
            # Parse response
            response_text = response.content.strip()
            
            # Extract JSON from response
            if '```json' in response_text:
                response_text = response_text.split('```json')[1].split('```')[0].strip()
            elif '```' in response_text:
                response_text = response_text.split('```')[1].split('```')[0].strip()
            
            result = json.loads(response_text)
            intent = result.get('intent', 'unclear_request')
            confidence = float(result.get('confidence', 0.5))
            reasoning = result.get('reasoning', 'LLM classification')
            
            # Validate intent
            if intent not in available_intents:
                intent = 'unclear_request'
                confidence = 0.3
            
            return {
                'intent': intent,
                'confidence': confidence,
                'entities': {},  # LLM doesn't extract entities in this implementation
                'method': 'llm_real',
                'reasoning': reasoning
            }
            
        except Exception as e:
            raise Exception(f"LLM classification error: {e}")
    
    def classify_intent_and_extract_entities(self, text: str) -> tuple:
        """Compatibility method."""
        result = self.classify_intent(text)
        return result['intent'], result['entities'], result['confidence']

class EnsembleClassifier:
    """
    Ensemble classifier that combines multiple approaches for maximum accuracy.
    """
    
    def __init__(self, llm_rate_limit_delay: float = 2.0):
        self.classifiers = {
            'rule': ImprovedRuleBasedClassifier(),
            'hybrid': HybridNLUClassifier(),
            'llm': LLMIntentClassifier(rate_limit_delay=llm_rate_limit_delay)
        }
        self.intent_mapper = IntentMapper()
        
        # Weights for each classifier (can be tuned based on performance)
        self.weights = {
            'rule': 0.3,
            'hybrid': 0.4,
            'llm': 0.3
        }
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Ensemble classification using weighted voting."""
        predictions = {}
        intent_votes = {}
        
        # Get predictions from all classifiers
        for name, classifier in self.classifiers.items():
            try:
                result = classifier.classify_intent(text)
                predictions[name] = result
                
                intent = result['intent']
                confidence = result['confidence']
                weight = self.weights[name]
                
                # Weighted voting
                if intent not in intent_votes:
                    intent_votes[intent] = 0
                intent_votes[intent] += confidence * weight
                
            except Exception as e:
                print(f"⚠️  Classifier {name} failed: {str(e)}")
                continue
        
        if not intent_votes:
            return {
                'intent': 'information_request',
                'confidence': 0.1,
                'entities': [],
                'method': 'ensemble_fallback'
            }
        
        # Select best intent
        best_intent = max(intent_votes, key=intent_votes.get)
        total_votes = sum(intent_votes.values())
        confidence = intent_votes[best_intent] / total_votes if total_votes > 0 else 0.1
        
        return {
            'intent': best_intent,
            'confidence': min(confidence, 0.95),
            'entities': [],
            'method': 'ensemble',
            'individual_predictions': predictions,
            'vote_distribution': intent_votes
        }
    
    def classify_intent_and_extract_entities(self, text: str) -> tuple:
        """Compatibility method."""
        result = self.classify_intent(text)
        return result['intent'], result['entities'], result['confidence']

# Test the improved classifiers
if __name__ == "__main__":
    print("🧪 Testing Improved Classifiers")
    print("=" * 40)
    
    test_cases = [
        "Hello, I need to schedule an appointment",
        "Can I speak to someone please?",
        "I have a complaint about your service",
        "What are your hours?",
        "This is an emergency!",
        "I want to leave a message",
        "Transfer me to billing",
        "My computer isn't working",
        "Goodbye, thank you"
    ]
    
    classifiers = {
        "Improved Rule-Based": ImprovedRuleBasedClassifier(),
        "Hybrid NLU": HybridNLUClassifier(),
        "LLM Simulated": LLMIntentClassifier(),
        "Ensemble": EnsembleClassifier()
    }
    
    for text in test_cases:
        print(f"\n📝 Text: '{text}'")
        print("-" * 30)
        
        for name, classifier in classifiers.items():
            try:
                result = classifier.classify_intent(text)
                intent = result['intent']
                confidence = result['confidence']
                method = result.get('method', 'unknown')
                
                print(f"{name:20} → {intent:20} ({confidence:.1%}) [{method}]")
            except Exception as e:
                print(f"{name:20} → ERROR: {str(e)}")
    
    print("\n✅ Improved classifiers ready for evaluation!")