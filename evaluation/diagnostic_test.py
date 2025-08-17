import os
import sys
import json
from typing import Dict, List, Any

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.improved_classifiers import ImprovedRuleBasedClassifier
from server.nlu.optimized_transformer_classifier import OptimizedTransformerClassifier

class DiagnosticTester:
    """Diagnostic testing to identify issues with classifiers"""
    
    def __init__(self):
        self.test_cases = [
            {"text": "Hello, how are you today?", "intent": "greeting"},
            {"text": "Can I leave a message for John?", "intent": "message_taking"},
            {"text": "What are your business hours?", "intent": "information_request"},
            {"text": "I need technical support", "intent": "technical_support"},
            {"text": "I'd like to schedule an appointment", "intent": "appointment_booking"},
        ]
    
    def diagnose_rule_based_classifier(self):
        """Diagnose issues with rule-based classifier"""
        print("🔍 Diagnosing Rule-Based Classifier")
        print("=" * 40)
        
        try:
            classifier = ImprovedRuleBasedClassifier()
            
            # Check if classifier has required methods
            print(f"✅ Classifier initialized: {type(classifier)}")
            print(f"✅ Has classify_intent method: {hasattr(classifier, 'classify_intent')}")
            
            # Test each case individually
            for i, test_case in enumerate(self.test_cases, 1):
                print(f"\nTest {i}: '{test_case['text']}'")
                print(f"Expected: {test_case['intent']}")
                
                try:
                    result = classifier.classify_intent(test_case['text'])
                    print(f"Result type: {type(result)}")
                    print(f"Result value: {result}")
                    
                    if isinstance(result, tuple):
                        intent, confidence = result
                        print(f"Predicted: {intent} (confidence: {confidence})")
                    else:
                        print(f"Predicted: {result} (no confidence)")
                        
                except Exception as e:
                    print(f"❌ Error: {e}")
            
            # Check available intents
            if hasattr(classifier, 'intents'):
                print(f"\n📋 Available intents: {classifier.intents}")
            
            if hasattr(classifier, 'keywords'):
                print(f"\n🔑 Keywords mapping: {dict(list(classifier.keywords.items())[:5])}...")  # Show first 5
                
        except Exception as e:
            print(f"❌ Failed to initialize rule-based classifier: {e}")
    
    def diagnose_transformer_classifier(self, model_name: str = "distilbert-base-uncased"):
        """Diagnose issues with transformer classifier"""
        print(f"\n🔍 Diagnosing Transformer Classifier ({model_name})")
        print("=" * 50)
        
        try:
            classifier = OptimizedTransformerClassifier(
                model_name=model_name,
                confidence_threshold=0.1  # Very low threshold for diagnosis
            )
            
            print(f"✅ Classifier initialized: {type(classifier)}")
            print(f"✅ Model info: {classifier.get_model_info()}")
            
            # Test each case individually
            for i, test_case in enumerate(self.test_cases, 1):
                print(f"\nTest {i}: '{test_case['text']}'")
                print(f"Expected: {test_case['intent']}")
                
                try:
                    intent, confidence = classifier.classify_text(test_case['text'])
                    print(f"Predicted: {intent} (confidence: {confidence:.3f})")
                    
                    # Get detailed predictions for all intents
                    if hasattr(classifier, 'get_all_predictions'):
                        all_preds = classifier.get_all_predictions(test_case['text'])
                        print(f"All predictions: {all_preds}")
                        
                except Exception as e:
                    print(f"❌ Error: {e}")
            
            # Test with different confidence thresholds
            print("\n🎯 Testing different confidence thresholds:")
            test_text = "Hello, how are you?"
            for threshold in [0.1, 0.3, 0.5, 0.7, 0.9]:
                classifier.confidence_threshold = threshold
                try:
                    intent, conf = classifier.classify_text(test_text)
                    print(f"Threshold {threshold}: {intent} ({conf:.3f})")
                except Exception as e:
                    print(f"Threshold {threshold}: Error - {e}")
                    
        except Exception as e:
            print(f"❌ Failed to initialize transformer classifier: {e}")
    
    def test_intent_mapping(self):
        """Test intent mapping and available intents"""
        print("\n🗺️ Testing Intent Mapping")
        print("=" * 30)
        
        # Check what intents are expected vs available
        expected_intents = set([case['intent'] for case in self.test_cases])
        print(f"Expected intents: {expected_intents}")
        
        # Try to load intent definitions
        try:
            from server.nlu.enhanced_intent_classifier import ESTABLISHED_INTENTS
            print(f"Established intents: {ESTABLISHED_INTENTS}")
        except ImportError:
            print("❌ Could not import ESTABLISHED_INTENTS")
        
        # Check training data
        training_files = [
            'enhanced_training_data.json',
            'training_data.json',
            'server/nlu/training_data.json'
        ]
        
        for file_path in training_files:
            full_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), file_path)
            if os.path.exists(full_path):
                try:
                    with open(full_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    if isinstance(data, list) and data:
                        sample_intents = set([item.get('intent', 'unknown') for item in data[:10]])
                        print(f"\n📄 {file_path} sample intents: {sample_intents}")
                        print(f"📊 Total examples: {len(data)}")
                    
                except Exception as e:
                    print(f"❌ Error reading {file_path}: {e}")
    
    def create_improved_test_data(self):
        """Create improved test data with better examples"""
        print("\n📝 Creating Improved Test Data")
        print("=" * 35)
        
        improved_examples = {
            'greeting': [
                "Hello", "Hi there", "Good morning", "Hey", "Greetings",
                "Goodbye", "Bye", "See you later", "Take care", "Have a good day"
            ],
            'message_taking': [
                "Can I leave a message?", "Please take a message", "Tell them I called",
                "I'd like to leave a message for John", "Can you record this message?",
                "Let them know I stopped by", "Please give them this message"
            ],
            'information_request': [
                "What are your hours?", "When are you open?", "What's your address?",
                "How much does this cost?", "What services do you offer?",
                "Can you give me information about?", "I need details about"
            ],
            'technical_support': [
                "I have a technical problem", "Something is broken", "I need help",
                "This isn't working", "I have a complaint", "There's an error",
                "I need technical assistance", "Can you fix this?"
            ],
            'appointment_booking': [
                "I'd like to schedule an appointment", "Can I book a meeting?",
                "When are you available?", "I need to make an appointment",
                "Can we set up a time?", "I want to reserve a slot"
            ]
        }
        
        # Test with improved examples
        print("Testing with improved examples:")
        
        try:
            rule_classifier = ImprovedRuleBasedClassifier()
            transformer_classifier = OptimizedTransformerClassifier(model_name="distilbert-base-uncased")
            
            for intent, examples in improved_examples.items():
                print(f"\n{intent.upper()}:")
                rule_correct = 0
                trans_correct = 0
                
                for example in examples[:3]:  # Test first 3 examples
                    # Rule-based test
                    try:
                        rule_result = rule_classifier.classify_intent(example)
                        if isinstance(rule_result, tuple):
                            rule_pred = rule_result[0]
                        else:
                            rule_pred = rule_result
                        
                        if rule_pred == intent:
                            rule_correct += 1
                            print(f"  ✅ Rule: '{example}' -> {rule_pred}")
                        else:
                            print(f"  ❌ Rule: '{example}' -> {rule_pred} (expected {intent})")
                    except Exception as e:
                        print(f"  ❌ Rule error: {e}")
                    
                    # Transformer test
                    try:
                        trans_pred, trans_conf = transformer_classifier.classify_text(example)
                        if trans_pred == intent:
                            trans_correct += 1
                            print(f"  ✅ Trans: '{example}' -> {trans_pred} ({trans_conf:.3f})")
                        else:
                            print(f"  ❌ Trans: '{example}' -> {trans_pred} ({trans_conf:.3f}) (expected {intent})")
                    except Exception as e:
                        print(f"  ❌ Trans error: {e}")
                
                print(f"  📊 Rule accuracy: {rule_correct}/3, Transformer accuracy: {trans_correct}/3")
                
        except Exception as e:
            print(f"❌ Error in improved testing: {e}")
    
    def run_full_diagnosis(self):
        """Run complete diagnostic suite"""
        print("🏥 COMPREHENSIVE CLASSIFIER DIAGNOSIS")
        print("=" * 50)
        
        self.diagnose_rule_based_classifier()
        self.diagnose_transformer_classifier()
        self.test_intent_mapping()
        self.create_improved_test_data()
        
        print("\n🎯 DIAGNOSIS COMPLETE")
        print("=" * 25)

def main():
    """Main function"""
    tester = DiagnosticTester()
    tester.run_full_diagnosis()

if __name__ == "__main__":
    main()