import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("⚠️ Transformers not available. Install with: pip install transformers torch")
    TRANSFORMERS_AVAILABLE = False

from evaluation.improved_classifiers import ImprovedRuleBasedClassifier
from evaluation.intent_mapper import IntentMapper

class HighAccuracyAlbertClassifier:
    """
    Wrapper for the 99% accurate vineetsharma/customer-support-intent-albert model
    trained on the Bitext customer support dataset
    """
    
    def __init__(self):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library required for ALBERT model")
            
        self.model_name = "vineetsharma/customer-support-intent-albert"
        self.tokenizer = None
        self.model = None
        self.intent_mapper = IntentMapper()
        self.load_model()
        
        # Enhanced label mapping for better intent alignment
        self.enhanced_label_mapping = {
            # Common customer support intents from Bitext dataset
            'complaint': 'complaint',
            'compliment': 'feedback',
            'contact_customer_service': 'agent_availability',
            'contact_human_agent': 'agent_availability',
            'delivery_options': 'information_request',
            'delivery_period': 'information_request',
            'get_invoice': 'billing_support',
            'get_refund': 'billing_support',
            'newsletter_subscription': 'account_support',
            'payment_issue': 'billing_support',
            'place_order': 'appointment_booking',
            'recover_password': 'account_support',
            'registration_problems': 'account_support',
            'review': 'feedback',
            'switch_account': 'account_support',
            'track_order': 'information_request',
            'track_refund': 'billing_support',
            'cancel_order': 'account_support',
            'change_order': 'account_support',
            'check_cancellation_fee': 'billing_support',
            'check_invoice': 'billing_support',
            'check_payment_methods': 'billing_support',
            'check_refund_policy': 'information_request',
            'create_account': 'account_support',
            'delete_account': 'account_support',
            'edit_account': 'account_support',
            'get_receipt': 'billing_support',
            'set_up_shipping_address': 'account_support'
        }
    
    def load_model(self):
        """Load the high-accuracy ALBERT model and tokenizer"""
        try:
            print(f"🔄 Loading high-accuracy model {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.eval()  # Set to evaluation mode
            
            # Get label information
            if hasattr(self.model.config, 'id2label'):
                self.id2label = self.model.config.id2label
                print(f"📋 Model has {len(self.id2label)} labels")
                print(f"🎯 Sample labels: {list(self.id2label.values())[:10]}")
            else:
                print("⚠️ No label mapping found in model config")
                
            print(f"✅ High-accuracy ALBERT model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def map_bitext_intent(self, bitext_intent: str) -> str:
        """Map Bitext dataset intent to our call assistant intent system"""
        # Direct mapping if available
        if bitext_intent in self.enhanced_label_mapping:
            return self.enhanced_label_mapping[bitext_intent]
        
        # Fallback to intent mapper
        mapped = self.intent_mapper.map_to_primary_intent(bitext_intent)
        if mapped != 'unknown':
            return mapped
        
        # Keyword-based fallback mapping
        bitext_lower = bitext_intent.lower()
        
        if any(word in bitext_lower for word in ['complaint', 'problem', 'issue', 'wrong', 'error']):
            return 'complaint'
        elif any(word in bitext_lower for word in ['agent', 'human', 'representative', 'contact']):
            return 'agent_availability'
        elif any(word in bitext_lower for word in ['bill', 'payment', 'invoice', 'refund', 'charge']):
            return 'billing_support'
        elif any(word in bitext_lower for word in ['account', 'profile', 'password', 'login']):
            return 'account_support'
        elif any(word in bitext_lower for word in ['information', 'help', 'question', 'how']):
            return 'information_request'
        elif any(word in bitext_lower for word in ['feedback', 'review', 'compliment']):
            return 'feedback'
        elif any(word in bitext_lower for word in ['appointment', 'book', 'schedule', 'order']):
            return 'appointment_booking'
        elif any(word in bitext_lower for word in ['transfer', 'connect', 'route']):
            return 'transfer_request'
        elif any(word in bitext_lower for word in ['technical', 'tech', 'support', 'fix']):
            return 'technical_support'
        elif any(word in bitext_lower for word in ['message', 'voicemail', 'note']):
            return 'message_taking'
        
        return 'information_request'  # Safe fallback
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Classify intent using high-accuracy ALBERT model"""
        start_time = time.time()
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                padding=True,
                max_length=512
            )
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class_id = torch.argmax(predictions, dim=-1).item()
                confidence = torch.max(predictions).item()
            
            # Map to our intent system
            raw_intent = self.id2label.get(predicted_class_id, f"unknown_{predicted_class_id}")
            mapped_intent = self.map_bitext_intent(raw_intent)
            
            inference_time = time.time() - start_time
            
            return {
                'intent': mapped_intent,
                'confidence': confidence,
                'raw_bitext_intent': raw_intent,
                'inference_time_ms': inference_time * 1000,
                'method': 'high_accuracy_albert',
                'model_name': self.model_name
            }
            
        except Exception as e:
            return {
                'intent': 'unknown',
                'confidence': 0.0,
                'error': str(e),
                'inference_time_ms': (time.time() - start_time) * 1000,
                'method': 'high_accuracy_albert'
            }

class AlbertEnhancedClassifier:
    """
    Enhanced classifier that combines rule-based speed with 99% accurate ALBERT fallback
    """
    
    def __init__(self, rule_confidence_threshold: float = 0.8, albert_confidence_threshold: float = 0.7):
        self.rule_based = ImprovedRuleBasedClassifier()
        
        # Initialize ALBERT model if available
        self.albert_model = None
        if TRANSFORMERS_AVAILABLE:
            try:
                self.albert_model = HighAccuracyAlbertClassifier()
                print("✅ High-accuracy ALBERT model initialized")
            except Exception as e:
                print(f"⚠️ Could not initialize ALBERT model: {e}")
        
        self.rule_confidence_threshold = rule_confidence_threshold
        self.albert_confidence_threshold = albert_confidence_threshold
        
        # Performance tracking
        self.method_counts = {
            'rule_based_high_confidence': 0,
            'albert_high_confidence': 0,
            'albert_fallback': 0,
            'rule_based_fallback': 0
        }
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Intelligent classification using rule-based + high-accuracy ALBERT"""
        start_time = time.time()
        
        # Step 1: Try rule-based classification
        rule_result = self.rule_based.classify_intent(text)
        
        # Step 2: If rule-based has high confidence, use it (fastest path)
        if rule_result['confidence'] >= self.rule_confidence_threshold:
            self.method_counts['rule_based_high_confidence'] += 1
            rule_result['method'] = 'rule_based_high_confidence'
            rule_result['inference_time_ms'] = (time.time() - start_time) * 1000
            return rule_result
        
        # Step 3: Use high-accuracy ALBERT for better classification
        if self.albert_model:
            albert_result = self.albert_model.classify_intent(text)
            
            # If ALBERT has high confidence, use it
            if albert_result['confidence'] >= self.albert_confidence_threshold:
                self.method_counts['albert_high_confidence'] += 1
                albert_result['method'] = 'albert_high_confidence'
                albert_result['rule_based_result'] = rule_result
                albert_result['inference_time_ms'] = (time.time() - start_time) * 1000
                return albert_result
            
            # If ALBERT has higher confidence than rule-based, use ALBERT
            if albert_result['confidence'] > rule_result['confidence']:
                self.method_counts['albert_fallback'] += 1
                albert_result['method'] = 'albert_fallback'
                albert_result['rule_based_result'] = rule_result
                albert_result['inference_time_ms'] = (time.time() - start_time) * 1000
                return albert_result
        
        # Step 4: Fallback to rule-based if ALBERT not available or lower confidence
        self.method_counts['rule_based_fallback'] += 1
        rule_result['method'] = 'rule_based_fallback'
        rule_result['inference_time_ms'] = (time.time() - start_time) * 1000
        return rule_result
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        total_calls = sum(self.method_counts.values())
        if total_calls == 0:
            return {"message": "No classifications performed yet"}
        
        return {
            'total_classifications': total_calls,
            'method_distribution': {
                method: {
                    'count': count,
                    'percentage': (count / total_calls) * 100
                }
                for method, count in self.method_counts.items()
            },
            'rule_based_usage': (
                (self.method_counts['rule_based_high_confidence'] + 
                 self.method_counts['rule_based_fallback']) / total_calls
            ) * 100,
            'albert_usage': (
                (self.method_counts['albert_high_confidence'] + 
                 self.method_counts['albert_fallback']) / total_calls
            ) * 100
        }
    
    def reset_stats(self):
        """Reset performance statistics"""
        for key in self.method_counts:
            self.method_counts[key] = 0
    
    def classify_intent_and_extract_entities(self, text: str, previous_intent: Optional[str] = None) -> tuple:
        """Wrapper method to match the expected interface for the classifier manager"""
        result = self.classify_intent(text)
        
        # Extract intent, entities (empty dict for now), and confidence
        intent = result.get('intent', 'other_request')
        entities = {}  # ALBERT model doesn't extract entities, so return empty dict
        confidence = result.get('confidence', 0.0)
        
        # Apply conversation context logic to avoid repeated greeting detection
        if previous_intent and self._should_suppress_greeting(intent, previous_intent, text):
            # If we already had a greeting and this looks like a greeting again,
            # treat it as a general inquiry or other request instead
            intent = 'information_request' if any(word in text.lower() for word in ['help', 'need', 'want', 'can', 'could']) else 'other_request'
            confidence = max(0.6, confidence * 0.8)  # Reduce confidence slightly
        
        return intent, entities, confidence
    
    def _should_suppress_greeting(self, current_intent: str, previous_intent: str, text: str) -> bool:
        """Determine if we should suppress greeting detection based on conversation context"""
        # If the previous intent was already a greeting, and current is also greeting
        if previous_intent == 'greeting' and current_intent == 'greeting':
            # Check if this is likely a continuation rather than a new greeting
            greeting_words = ['hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening']
            text_lower = text.lower()
            
            # If it's just a standalone greeting word, it might be a repeat
            if any(greeting in text_lower for greeting in greeting_words) and len(text.split()) <= 3:
                return True
            
            # If it contains action words after greeting, it's likely not just a greeting
            action_words = ['help', 'need', 'want', 'can', 'could', 'would', 'looking', 'trying']
            if any(action in text_lower for action in action_words):
                return True
        
        return False

if __name__ == "__main__":
    # Quick test
    print("🧪 Testing Albert Enhanced Classifier...")
    
    classifier = AlbertEnhancedClassifier()
    
    test_cases = [
        "Hello, I need help with my account",
        "I want to speak to a human agent",
        "There's an error in my billing",
        "Can you help me reset my password?",
        "I have a complaint about your service",
        "What are your business hours?"
    ]
    
    for text in test_cases:
        result = classifier.classify_intent(text)
        print(f"\n📝 Text: {text}")
        print(f"🎯 Intent: {result['intent']}")
        print(f"📊 Confidence: {result['confidence']:.3f}")
        print(f"⚡ Method: {result['method']}")
        print(f"⏱️ Time: {result['inference_time_ms']:.2f}ms")
    
    print("\n📈 Performance Stats:")
    stats = classifier.get_performance_stats()
    print(json.dumps(stats, indent=2))