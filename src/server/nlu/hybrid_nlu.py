import os
import sys
import logging
from typing import Tuple, Dict, Any, Optional

# Add the project root to the path to import evaluation modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from evaluation.improved_classifiers import HybridNLUClassifier
from evaluation.intent_mapper import IntentMapper

# Configure logging
logger = logging.getLogger(__name__)

class ProductionHybridNLU:
    """
    Production-ready Hybrid NLU classifier that integrates the best-performing
    Hybrid model from evaluation into the main server application.
    """
    
    def __init__(self):
        self.classifier = None
        self.intent_mapper = IntentMapper()
        self._initialize_classifier()
    
    def _initialize_classifier(self):
        """Initialize the hybrid classifier with error handling."""
        try:
            logger.info("Initializing Hybrid NLU classifier...")
            self.classifier = HybridNLUClassifier()
            logger.info("✅ Hybrid NLU classifier initialized successfully")
        except Exception as e:
            logger.error(f"❌ Failed to initialize Hybrid NLU classifier: {e}")
            raise
    
    def classify_intent_and_extract_entities(
        self, 
        text: str, 
        previous_intent: Optional[str] = None,
        conversation_context: Optional[Dict] = None
    ) -> Tuple[str, Dict[str, Any], float]:
        """
        Main classification method that maintains compatibility with the existing API.
        
        Args:
            text: Input text to classify
            previous_intent: Previous intent for context (optional)
            conversation_context: Additional conversation context (optional)
            
        Returns:
            Tuple of (intent, entities, confidence)
        """
        if not self.classifier:
            raise RuntimeError("Hybrid NLU classifier not initialized")
        
        try:
            # Use the hybrid classifier
            result = self.classifier.classify_intent(text)
            
            intent = result['intent']
            confidence = result['confidence']
            entities = result.get('entities', {})
            method = result.get('method', 'unknown')
            
            # Ensure entities is always a dictionary for API compatibility
            if isinstance(entities, list):
                entities = {}
            elif entities is None:
                entities = {}
            
            # Log the classification details
            logger.info(f"Hybrid NLU - Text: '{text}' → Intent: {intent} (Confidence: {confidence:.2f}, Method: {method})")
            
            # Handle contextual responses if previous intent is provided
            if previous_intent and self._is_contextual_response(text):
                contextual_intent, contextual_confidence = self._handle_contextual_response(
                    text, previous_intent
                )
                if contextual_intent:
                    logger.info(f"Contextual override: {intent} → {contextual_intent} (Context: {previous_intent})")
                    return contextual_intent, entities, contextual_confidence
            
            return intent, entities, confidence
            
        except Exception as e:
            logger.error(f"Error in Hybrid NLU classification: {e}")
            # Fallback to a safe default
            return "general_inquiry", {}, 0.1
    
    def _is_contextual_response(self, text: str) -> bool:
        """Check if the text is a contextual response (yes/no, short answers)."""
        text_lower = text.lower().strip()
        contextual_patterns = [
            r'^(yes|yeah|yep|sure|ok|okay|alright)$',
            r'^(no|nope|nah|not really)$',
            r'^(maybe|perhaps|possibly)$'
        ]
        
        import re
        for pattern in contextual_patterns:
            if re.match(pattern, text_lower):
                return True
        
        return len(text.split()) <= 3 and any(word in text_lower for word in 
                                             ['yes', 'no', 'ok', 'sure', 'maybe'])
    
    def _handle_contextual_response(self, text: str, previous_intent: str) -> Tuple[Optional[str], float]:
        """Handle contextual responses based on previous intent."""
        text_lower = text.lower().strip()
        
        # Define contextual mappings
        contextual_mappings = {
            'agent_availability': {
                'positive': 'agent_availability',
                'negative': 'goodbye'
            },
            'appointment_booking': {
                'positive': 'appointment_booking',
                'negative': 'general_inquiry'
            },
            'technical_support': {
                'positive': 'technical_support',
                'negative': 'general_inquiry'
            }
        }
        
        # Check for positive responses
        if any(word in text_lower for word in ['yes', 'yeah', 'yep', 'sure', 'ok', 'okay', 'alright']):
            if previous_intent in contextual_mappings:
                return contextual_mappings[previous_intent]['positive'], 0.85
        
        # Check for negative responses
        elif any(word in text_lower for word in ['no', 'nope', 'nah', 'not really']):
            if previous_intent in contextual_mappings:
                return contextual_mappings[previous_intent]['negative'], 0.85
        
        return None, 0.0
    
    def get_classifier_info(self) -> Dict[str, Any]:
        """Get information about the current classifier."""
        return {
            'name': 'Hybrid NLU',
            'version': '1.0',
            'description': 'Production Hybrid NLU combining rule-based and ML approaches',
            'accuracy': '78%',
            'speed': '48 predictions/sec',
            'method': 'hybrid (rule-based + ML)',
            'initialized': self.classifier is not None
        }

# Global instance for the server
_hybrid_nlu_instance = None

def get_hybrid_nlu() -> ProductionHybridNLU:
    """Get or create the global Hybrid NLU instance."""
    global _hybrid_nlu_instance
    if _hybrid_nlu_instance is None:
        _hybrid_nlu_instance = ProductionHybridNLU()
    return _hybrid_nlu_instance

def classify_intent_and_extract_entities(
    text: str, 
    previous_intent: Optional[str] = None,
    conversation_context: Optional[Dict] = None
) -> Tuple[str, Dict[str, Any], float]:
    """Main entry point for intent classification - maintains API compatibility."""
    hybrid_nlu = get_hybrid_nlu()
    return hybrid_nlu.classify_intent_and_extract_entities(
        text, previous_intent, conversation_context
    )

if __name__ == "__main__":
    # Test the hybrid NLU
    print("🧪 Testing Production Hybrid NLU")
    print("=" * 40)
    
    test_phrases = [
        "Hello, I need help with my account",
        "Can I speak to someone please?",
        "I want to schedule an appointment",
        "What are your business hours?",
        "This is an emergency!",
        "I have a complaint about your service",
        "Transfer me to technical support",
        "I'd like to leave a message",
        "Thank you, goodbye"
    ]
    
    hybrid_nlu = get_hybrid_nlu()
    
    for phrase in test_phrases:
        intent, entities, confidence = hybrid_nlu.classify_intent_and_extract_entities(phrase)
        print(f"Text: '{phrase}'")
        print(f"Intent: {intent} (Confidence: {confidence:.2f})")
        print(f"Entities: {entities}")
        print("-" * 50)
    
    # Test contextual responses
    print("\n🔄 Testing Contextual Responses")
    print("=" * 40)
    
    previous_intent = "agent_availability"
    contextual_responses = ["Yes, please", "No thanks", "Maybe later"]
    
    for response in contextual_responses:
        intent, entities, confidence = hybrid_nlu.classify_intent_and_extract_entities(
            response, previous_intent=previous_intent
        )
        print(f"Response: '{response}' (Context: {previous_intent})")
        print(f"Intent: {intent} (Confidence: {confidence:.2f})")
        print("-" * 30)
    
    # Show classifier info
    print("\n📊 Classifier Information")
    print("=" * 40)
    info = hybrid_nlu.get_classifier_info()
    for key, value in info.items():
        print(f"{key}: {value}")