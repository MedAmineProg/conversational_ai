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

from evaluation.improved_classifiers import ImprovedRuleBasedClassifier, EnsembleClassifier
from evaluation.intent_mapper import IntentMapper

class AlbertIntentClassifier:
    """
    Wrapper for vineetsharma/customer-support-intent-albert model
    """
    
    def __init__(self):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library required for ALBERT model")
            
        self.model_name = "vineetsharma/customer-support-intent-albert"
        self.tokenizer = None
        self.model = None
        self.intent_mapper = IntentMapper()
        self.load_model()
        
        # Map ALBERT model outputs to our intent system
        # Note: We'll need to inspect the model's config to get actual labels
        self.label_mapping = {
            # This will be populated after model inspection
        }
    
    def load_model(self):
        """Load the ALBERT model and tokenizer"""
        try:
            print(f"🔄 Loading {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.eval()  # Set to evaluation mode
            
            # Get label information
            if hasattr(self.model.config, 'id2label'):
                self.label_mapping = self.model.config.id2label
                print(f"📋 Model labels: {list(self.label_mapping.values())}")
            else:
                print("⚠️ No label mapping found in model config")
                
            print(f"✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Classify intent using ALBERT model"""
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
            raw_intent = self.label_mapping.get(predicted_class_id, f"unknown_{predicted_class_id}")
            mapped_intent = self.intent_mapper.map_to_primary_intent(raw_intent)
            
            inference_time = time.time() - start_time
            
            return {
                'intent': mapped_intent,
                'confidence': confidence,
                'raw_intent': raw_intent,
                'inference_time_ms': inference_time * 1000,
                'method': 'albert_transformer',
                'model_name': self.model_name
            }
            
        except Exception as e:
            return {
                'intent': 'unknown',
                'confidence': 0.0,
                'error': str(e),
                'inference_time_ms': (time.time() - start_time) * 1000,
                'method': 'albert_transformer'
            }
    
    def classify_intent_and_extract_entities(self, text: str) -> tuple:
        """Compatibility method for evaluation framework"""
        result = self.classify_intent(text)
        return result['intent'], result['confidence']

class ComprehensiveModelEvaluator:
    """
    Evaluate ALBERT model against our existing classifiers
    """
    
    def __init__(self):
        self.classifiers = {}
        self.test_data = []
        self.results = {}
        
    def setup_classifiers(self):
        """Initialize all classifiers for comparison"""
        print("🔧 Setting up classifiers...")
        
        # Rule-based classifier
        self.classifiers['rule_based'] = ImprovedRuleBasedClassifier()
        
        # Ensemble classifier
        self.classifiers['ensemble'] = EnsembleClassifier()
        
        # ALBERT classifier (if available)
        if TRANSFORMERS_AVAILABLE:
            try:
                self.classifiers['albert'] = AlbertIntentClassifier()
                print("✅ ALBERT classifier loaded")
            except Exception as e:
                print(f"❌ Failed to load ALBERT classifier: {e}")
        
        print(f"📊 Loaded {len(self.classifiers)} classifiers")
    
    def load_test_data(self):
        """Load test data for evaluation"""
        # Use our standard test cases
        self.test_data = [
            {"text": "Hello, I need to schedule an appointment", "expected": "appointment_booking"},
            {"text": "Can I speak to someone please?", "expected": "agent_availability"},
            {"text": "I have a complaint about your service", "expected": "complaint"},
            {"text": "What are your hours?", "expected": "information_request"},
            {"text": "This is an emergency!", "expected": "emergency"},
            {"text": "I want to leave a message", "expected": "message_taking"},
            {"text": "Transfer me to billing", "expected": "transfer_request"},
            {"text": "My computer isn't working", "expected": "technical_support"},
            {"text": "Goodbye, thank you", "expected": "goodbye"},
            {"text": "Hi there, how are you?", "expected": "greeting"},
            {"text": "I need help with my account", "expected": "account_support"},
            {"text": "Can you help me reset my password?", "expected": "technical_support"},
            {"text": "I want to cancel my subscription", "expected": "account_support"},
            {"text": "What's the weather like?", "expected": "information_request"},
            {"text": "Please hold while I transfer you", "expected": "transfer_request"},
            {"text": "I'm very satisfied with your service", "expected": "feedback"},
            {"text": "Can I get a refund?", "expected": "billing_support"},
            {"text": "How do I update my profile?", "expected": "account_support"},
            {"text": "I need technical assistance", "expected": "technical_support"},
            {"text": "Thank you for your help", "expected": "goodbye"}
        ]
        
        print(f"📝 Loaded {len(self.test_data)} test cases")
    
    def evaluate_classifier(self, name: str, classifier) -> Dict[str, Any]:
        """Evaluate a single classifier"""
        print(f"🧪 Evaluating {name}...")
        
        correct_predictions = 0
        total_predictions = len(self.test_data)
        inference_times = []
        detailed_results = []
        
        for i, test_case in enumerate(self.test_data):
            text = test_case['text']
            expected = test_case['expected']
            
            try:
                result = classifier.classify_intent(text)
                predicted = result['intent']
                confidence = result['confidence']
                inference_time = result.get('inference_time_ms', 0)
                
                is_correct = predicted == expected
                if is_correct:
                    correct_predictions += 1
                
                inference_times.append(inference_time)
                
                detailed_results.append({
                    'text': text,
                    'expected': expected,
                    'predicted': predicted,
                    'confidence': confidence,
                    'correct': is_correct,
                    'inference_time_ms': inference_time
                })
                
                # Progress indicator
                if (i + 1) % 5 == 0:
                    print(f"  Progress: {i + 1}/{total_predictions}")
                    
            except Exception as e:
                print(f"  ❌ Error on test case {i + 1}: {e}")
                detailed_results.append({
                    'text': text,
                    'expected': expected,
                    'predicted': 'error',
                    'confidence': 0.0,
                    'correct': False,
                    'error': str(e),
                    'inference_time_ms': 0
                })
        
        accuracy = correct_predictions / total_predictions
        avg_inference_time = np.mean(inference_times) if inference_times else 0
        
        return {
            'accuracy': accuracy,
            'correct_predictions': correct_predictions,
            'total_predictions': total_predictions,
            'avg_inference_time_ms': avg_inference_time,
            'detailed_results': detailed_results
        }
    
    def run_evaluation(self):
        """Run comprehensive evaluation"""
        print("🚀 Starting comprehensive model evaluation")
        print("=" * 50)
        
        self.setup_classifiers()
        self.load_test_data()
        
        # Evaluate each classifier
        for name, classifier in self.classifiers.items():
            self.results[name] = self.evaluate_classifier(name, classifier)
        
        # Print summary
        self.print_summary()
        
        # Save results
        self.save_results()
    
    def print_summary(self):
        """Print evaluation summary"""
        print("\n📊 EVALUATION SUMMARY")
        print("=" * 50)
        
        # Sort by accuracy
        sorted_results = sorted(
            self.results.items(), 
            key=lambda x: x[1]['accuracy'], 
            reverse=True
        )
        
        print(f"{'Model':<20} {'Accuracy':<10} {'Avg Time (ms)':<15} {'Status':<10}")
        print("-" * 60)
        
        for name, result in sorted_results:
            accuracy = result['accuracy'] * 100
            avg_time = result['avg_inference_time_ms']
            
            if accuracy >= 70:
                status = "✅ Excellent"
            elif accuracy >= 50:
                status = "🟡 Good"
            else:
                status = "❌ Needs Work"
            
            print(f"{name:<20} {accuracy:<9.1f}% {avg_time:<14.1f} {status}")
        
        # Best performer
        best_model = sorted_results[0]
        print(f"\n🏆 Best Performer: {best_model[0]} ({best_model[1]['accuracy']*100:.1f}% accuracy)")
    
    def save_results(self):
        """Save detailed results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"albert_model_evaluation_{timestamp}.json"
        filepath = os.path.join("evaluation_results", filename)
        
        # Ensure directory exists
        os.makedirs("evaluation_results", exist_ok=True)
        
        # Prepare results for JSON serialization
        json_results = {
            'timestamp': timestamp,
            'evaluation_type': 'albert_model_comparison',
            'test_cases_count': len(self.test_data),
            'classifiers_evaluated': list(self.results.keys()),
            'results': self.results,
            'summary': {
                name: {
                    'accuracy': result['accuracy'],
                    'avg_inference_time_ms': result['avg_inference_time_ms']
                }
                for name, result in self.results.items()
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        
        print(f"\n💾 Results saved to: {filepath}")

def main():
    """Main evaluation function"""
    print("🔬 ALBERT Model Evaluation")
    print("Testing vineetsharma/customer-support-intent-albert")
    print("=" * 60)
    
    if not TRANSFORMERS_AVAILABLE:
        print("❌ Transformers library not available")
        print("Install with: pip install transformers torch")
        return
    
    evaluator = ComprehensiveModelEvaluator()
    evaluator.run_evaluation()
    
    print("\n✅ Evaluation complete!")

if __name__ == "__main__":
    main()