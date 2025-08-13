import re
import spacy
import numpy as np
from typing import Tuple, Dict, Any, Optional, List
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import logging
from functools import lru_cache
import threading

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model cache singleton
class ModelCache:
    """Singleton class to cache heavy ML models and prevent reloading"""
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self._intent_classifier = None
            self._nlp_model = None
            self._initialized = True
            logger.info("ModelCache initialized")
    
    def get_intent_classifier(self):
        """Get cached BART intent classifier, load if not cached"""
        if self._intent_classifier is None:
            try:
                import torch
                
                # Determine device (GPU if available, otherwise CPU)
                device = 0 if torch.cuda.is_available() else -1
                device_name = "GPU (CUDA)" if device == 0 else "CPU"
                
                logger.info(f"Loading BART model for intent classification on {device_name}...")
                self._intent_classifier = pipeline(
                    "text-classification",
                    model="facebook/bart-large-mnli",
                    top_k=None,  # Updated from deprecated return_all_scores=True
                    device=device,  # Use GPU if available
                    batch_size=16 if device == 0 else 1  # Optimize batch size for GPU
                )
                logger.info(f"BART model loaded and cached successfully on {device_name} with batch processing")
            except Exception as e:
                logger.warning(f"Could not load BART model: {e}")
                self._intent_classifier = None
        return self._intent_classifier
    
    def get_nlp_model(self):
        """Get cached spaCy model, load if not cached"""
        if self._nlp_model is None:
            try:
                logger.info("Loading spaCy model...")
                self._nlp_model = spacy.load("en_core_web_sm")
                logger.info("spaCy model loaded and cached successfully")
            except OSError:
                logger.warning("spaCy en_core_web_sm model not found. Using basic entity extraction.")
                self._nlp_model = None
        return self._nlp_model

# Global cache instance
model_cache = ModelCache()

# --- Intent Definitions ---
INTENT_LEAVE_MESSAGE = "leave_message"
INTENT_ASK_HOURS = "ask_hours"
INTENT_SPEAK_TO_AGENT = "speak_to_agent"
INTENT_GREETING = "greeting"
INTENT_GOODBYE = "goodbye"
INTENT_THANK_YOU = "thank_you"
INTENT_CONFIRM = "confirm"
INTENT_DENY = "deny"
INTENT_OTHER_REQUEST = "other_request"
INTENT_GENERAL_INQUIRY = "general_inquiry"
INTENT_PRODUCT_INQUIRY = "product_inquiry"
INTENT_COMPLAINT = "complaint"
INTENT_APPOINTMENT = "appointment"
INTENT_PRICING = "pricing"
INTENT_LOCATION = "location"

# All available intents
ALL_INTENTS = [
    INTENT_LEAVE_MESSAGE, INTENT_ASK_HOURS, INTENT_SPEAK_TO_AGENT,
    INTENT_GREETING, INTENT_GOODBYE, INTENT_THANK_YOU, INTENT_CONFIRM,
    INTENT_DENY, INTENT_OTHER_REQUEST, INTENT_GENERAL_INQUIRY,
    INTENT_PRODUCT_INQUIRY, INTENT_COMPLAINT, INTENT_APPOINTMENT,
    INTENT_PRICING, INTENT_LOCATION
]

# Enhanced training data for intent classification
TRAINING_DATA = {
    INTENT_GREETING: [
        "hello", "hi there", "good morning", "good afternoon", "hey",
        "howdy", "greetings", "what's up", "hi how are you"
    ],
    INTENT_GOODBYE: [
        "goodbye", "bye", "see you later", "farewell", "talk to you later",
        "have a good day", "take care", "catch you later"
    ],
    INTENT_THANK_YOU: [
        "thank you", "thanks", "much appreciated", "thanks a lot",
        "i appreciate it", "grateful", "cheers"
    ],
    INTENT_LEAVE_MESSAGE: [
        "can i leave a message", "take a message please", "tell them i called",
        "let them know", "record a message", "message for john",
        "can you give them a message"
    ],
    INTENT_ASK_HOURS: [
        "what are your hours", "when are you open", "business hours",
        "are you open now", "what time do you close", "opening times",
        "when do you open", "hours of operation"
    ],
    INTENT_SPEAK_TO_AGENT: [
        "speak to someone", "talk to an agent", "human please",
        "customer service", "representative", "connect me to someone",
        "operator", "speak to a person", "get me a human"
    ],
    INTENT_CONFIRM: [
        "yes", "yeah", "sure", "ok", "alright", "affirmative",
        "that's right", "correct", "please do", "go ahead"
    ],
    INTENT_DENY: [
        "no", "nope", "nah", "negative", "don't", "not really",
        "i don't think so", "that's not right"
    ],
    INTENT_GENERAL_INQUIRY: [
        "tell me about your services", "what do you offer", "information please",
        "i have a question", "curious about", "can you help me",
        "what can you tell me"
    ],
    INTENT_PRODUCT_INQUIRY: [
        "product information", "do you have this product", "product details",
        "tell me about your products", "product support", "item details"
    ],
    INTENT_COMPLAINT: [
        "i have a complaint", "not satisfied", "problem with", "issue with",
        "disappointed", "unhappy with", "terrible service"
    ],
    INTENT_APPOINTMENT: [
        "schedule appointment", "book a meeting", "set up appointment",
        "when can i come in", "available times", "make appointment"
    ],
    INTENT_PRICING: [
        "how much does it cost", "what's the price", "pricing information",
        "cost of", "how expensive", "rates", "fees"
    ],
    INTENT_LOCATION: [
        "where are you located", "your address", "directions",
        "how to get there", "location", "where can i find you"
    ]
}

# Fallback keyword patterns (for robustness)
INTENT_KEYWORDS = {
    INTENT_LEAVE_MESSAGE: [
        r"leave.*message", r"take.*message", r"record.*message", r"tell them",
        r"let.*know", r"message for", r"give.*message"
    ],
    INTENT_ASK_HOURS: [
        r"what time.*open", r"when.*open", r"hours.*operation", r"business hours",
        r"opening times", r"are you open", r"what.*hours", r"when.*close"
    ],
    INTENT_SPEAK_TO_AGENT: [
        r"speak to.*", r"talk to.*agent", r"human", r"representative",
        r"customer service", r"connect me", r"operator", r"person",
        r"don't.*have.*agent", r"need.*agent", r"want.*agent", r"get.*agent"
    ],
    INTENT_GREETING: [
        r"hello", r"hi", r"hey", r"good morning", r"good afternoon", r"howdy"
    ],
    INTENT_GOODBYE: [
        r"bye", r"goodbye", r"see you", r"farewell", r"talk.*later", r"good day"
    ],
    INTENT_THANK_YOU: [
        r"thank", r"thanks", r"appreciate", r"grateful"
    ],
    INTENT_CONFIRM: [
        r"^yes$", r"^yeah$", r"^sure$", r"^ok$", r"^alright$", r"correct"
    ],
    INTENT_DENY: [
        r"^no$", r"^nope$", r"^nah$", r"negative", r"don't"
    ],
    INTENT_COMPLAINT: [
        r"complaint", r"problem", r"issue", r"disappointed", r"unhappy", r"terrible"
    ],
    INTENT_APPOINTMENT: [
        r"appointment", r"schedule", r"book", r"meeting", r"available times"
    ],
    INTENT_PRICING: [
        r"cost", r"price", r"pricing", r"expensive", r"rates", r"fees", r"how much"
    ],
    INTENT_LOCATION: [
        r"where.*located", r"address", r"directions", r"location", r"find you"
    ]
}

class EnhancedIntentClassifier:
    def __init__(self):
        self.nlp = None
        self.intent_classifier = None
        self.confidence_threshold = 0.7
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize models using cached instances"""
        # Use cached models from the global cache
        self.nlp = model_cache.get_nlp_model()
        self.intent_classifier = model_cache.get_intent_classifier()
        
        logger.info("Models initialized from cache")
    
    @lru_cache(maxsize=128)
    def _classify_with_transformer(self, text: str) -> Tuple[str, float]:
        """Use transformer model for intent classification with optimized batch processing"""
        if not self.intent_classifier:
            return None, 0.0
        
        try:
            # Create hypothesis for each intent
            hypotheses = [f"This message is about {intent.replace('_', ' ')}" for intent in ALL_INTENTS]
            
            # Batch process all hypotheses at once for GPU efficiency
            input_pairs = [f"{text} {hypothesis}" for hypothesis in hypotheses]
            
            # Process all inputs in a single batch to maximize GPU efficiency
            batch_results = self.intent_classifier(input_pairs)
            
            results = []
            for result in batch_results:
                # Get the entailment score - handle both old and new API formats
                if isinstance(result, list) and len(result) > 0:
                    if isinstance(result[0], dict):
                        # New API format
                        entailment_score = next((r['score'] for r in result if r['label'] == 'ENTAILMENT'), 0.0)
                    else:
                        # Handle different format
                        entailment_score = 0.0
                else:
                    entailment_score = 0.0
                results.append(entailment_score)
            
            # Find the intent with highest entailment score
            max_idx = np.argmax(results)
            max_score = results[max_idx]
            
            if max_score > self.confidence_threshold:
                return ALL_INTENTS[max_idx], max_score
            
        except Exception as e:
            logger.error(f"Error in transformer classification: {e}")
        
        return None, 0.0
    
    def _classify_with_keywords(self, text: str) -> Tuple[str, float]:
        """Fallback keyword-based classification"""
        text_lower = text.lower()
        
        for intent, patterns in INTENT_KEYWORDS.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return intent, 0.8  # High confidence for exact keyword match
        
        return INTENT_OTHER_REQUEST, 0.3
    
    def extract_entities(self, text: str) -> Dict[str, Any]:
        """Enhanced entity extraction using spaCy"""
        entities = {}
        
        if self.nlp:
            doc = self.nlp(text)
            
            # Extract named entities
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    entities['person'] = ent.text
                elif ent.label_ == "ORG":
                    entities['organization'] = ent.text
                elif ent.label_ == "TIME":
                    entities['time'] = ent.text
                elif ent.label_ == "DATE":
                    entities['date'] = ent.text
                elif ent.label_ == "MONEY":
                    entities['money'] = ent.text
                elif ent.label_ == "PRODUCT":
                    entities['product'] = ent.text
            
            # Extract phone numbers
            phone_pattern = r'\b(?:\+?1[-.]?)?\(?([0-9]{3})\)?[-.]?([0-9]{3})[-.]?([0-9]{4})\b'
            phone_match = re.search(phone_pattern, text)
            if phone_match:
                entities['phone'] = phone_match.group(0)
            
            # Extract email addresses
            email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            email_match = re.search(email_pattern, text)
            if email_match:
                entities['email'] = email_match.group(0)
        
        else:
            # Fallback to regex-based extraction
            name_patterns = [
                r"(?:message for|for|to)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
                r"(?:tell|ask)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+that",
                r"my name is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
                r"this is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
            ]
            
            for pattern in name_patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match and match.group(1):
                    entities['person'] = match.group(1).strip()
                    break
        
        return entities
    
    def classify_intent_and_extract_entities(
        self, 
        text: str, 
        previous_intent: Optional[str] = None,
        conversation_context: Optional[Dict] = None
    ) -> Tuple[str, Dict[str, Any], float]:
        """Enhanced intent classification with context awareness"""
        
        if not text or not text.strip():
            return INTENT_OTHER_REQUEST, {}, 0.1
        
        text = text.strip()
        
        # Handle contextual intents (confirm/deny)
        if previous_intent and len(text.split()) <= 3:  # Short responses are likely contextual
            contextual_intent, confidence = self._handle_contextual_response(text, previous_intent)
            if contextual_intent:
                return contextual_intent, self.extract_entities(text), confidence
        
        # Try transformer-based classification first
        transformer_intent, transformer_confidence = self._classify_with_transformer(text)
        
        # Try keyword-based classification
        keyword_intent, keyword_confidence = self._classify_with_keywords(text)
        
        # Choose the best classification
        if transformer_confidence > keyword_confidence and transformer_confidence > 0.6:
            final_intent = transformer_intent
            final_confidence = transformer_confidence
        elif keyword_confidence > 0.5:
            final_intent = keyword_intent
            final_confidence = keyword_confidence
        else:
            # Use transformer result even if confidence is lower
            final_intent = transformer_intent if transformer_intent else keyword_intent
            final_confidence = max(transformer_confidence, keyword_confidence)
        
        # Extract entities
        entities = self.extract_entities(text)
        
        return final_intent, entities, final_confidence
    
    def _handle_contextual_response(self, text: str, previous_intent: str) -> Tuple[Optional[str], float]:
        """Handle contextual responses like yes/no based on previous intent"""
        text_lower = text.lower().strip()
        
        # Positive responses
        positive_patterns = [r'^yes$', r'^yeah$', r'^yep$', r'^sure$', r'^ok$', r'^alright$', 
                           r'^absolutely$', r'^definitely$', r'please do', r'go ahead']
        
        # Negative responses (more specific to avoid false matches)
        negative_patterns = [r'^no$', r'^nope$', r'^nah$', r'^not really$', r"^don't$", 
                           r'^negative$', r"^i don't think so$", r"^no thanks$"]
        
        for pattern in positive_patterns:
            if re.search(pattern, text_lower):
                return INTENT_CONFIRM, 0.95
        
        for pattern in negative_patterns:
            if re.search(pattern, text_lower):
                return INTENT_DENY, 0.95
        
        return None, 0.0

# Global instance
_classifier_instance = None

def get_classifier() -> EnhancedIntentClassifier:
    """Get or create the global classifier instance"""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = EnhancedIntentClassifier()
    return _classifier_instance

def classify_intent_and_extract_entities(
    text: str, 
    previous_intent: Optional[str] = None,
    conversation_context: Optional[Dict] = None
) -> Tuple[str, Dict[str, Any], float]:
    """Main function for intent classification and entity extraction"""
    classifier = get_classifier()
    return classifier.classify_intent_and_extract_entities(text, previous_intent, conversation_context)

# Backward compatibility function
def extract_entities(text: str) -> Dict[str, Any]:
    """Extract entities from text"""
    classifier = get_classifier()
    return classifier.extract_entities(text)

if __name__ == "__main__":
    # Test the enhanced classifier
    test_phrases = [
        "Hello there, how are you?",
        "I want to speak to an agent please",
        "Can you tell me your business hours?",
        "I'd like to leave a message for John Smith",
        "What's the price of your premium service?",
        "I have a complaint about my recent order",
        "Where are you located?",
        "Can I schedule an appointment for tomorrow?",
        "Thank you so much for your help",
        "Yes, that sounds good",
        "No, I don't think so"
    ]
    
    classifier = get_classifier()
    
    print("=== Enhanced Intent Classification Test ===")
    for phrase in test_phrases:
        intent, entities, confidence = classify_intent_and_extract_entities(phrase)
        print(f"Text: '{phrase}'")
        print(f"Intent: {intent} (Confidence: {confidence:.2f})")
        print(f"Entities: {entities}")
        print("-" * 50)
    
    # Test contextual responses
    print("\n=== Contextual Response Test ===")
    previous_intent = INTENT_SPEAK_TO_AGENT
    contextual_responses = ["Yes", "No thanks", "Sure, that would be great"]
    
    for response in contextual_responses:
        intent, entities, confidence = classify_intent_and_extract_entities(
            response, previous_intent=previous_intent
        )
        print(f"Response: '{response}' (Context: {previous_intent})")
        print(f"Intent: {intent} (Confidence: {confidence:.2f})")
        print(f"Entities: {entities}")
        print("-" * 30)