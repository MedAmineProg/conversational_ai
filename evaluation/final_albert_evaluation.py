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
from evaluation.albert_domain_adapter import AlbertDomainAdapter

class FineTunedAlbertClassifier:
    """
    Classifier using the fine-tuned ALBERT model
    """
    
    def __init__(self, model_path: str = "fine_tuned_albert_call_assistant"):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library required for ALBERT model")
            
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the fine-tuned ALBERT model"""
        try:
            print(f"🔄 Loading fine-tuned model from {self.model_path}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            self.model.eval()
            
            # Get labels
            if hasattr(self.model.config, 'id2label'):
                self.id2label = self.model.config.id2label
                print(f"📋 Model has {len(self.id2label)} labels: {list(self.id2label.values())}")
            
            print(f"✅ Fine-tuned model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading fine-tuned model: {e}")
            raise
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Classify intent using fine-tuned ALBERT model"""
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
            
            # Get intent
            intent = self.id2label.get(predicted_class_id, 'unknown')
            
            inference_time = time.time() - start_time
            
            return {
                'intent': intent,
                'confidence': confidence,
                'inference_time_ms': inference_time * 1000,
                'method': 'fine_tuned_albert'
            }
            
        except Exception as e:
            return {
                'intent': 'unknown',
                'confidence': 0.0,
                'error': str(e),
                'inference_time_ms': (time.time() - start_time) * 1000,
                'method': 'fine_tuned_albert'
            }

class ComprehensiveAlbertEvaluator:
    """
    Comprehensive evaluation of all ALBERT approaches vs existing classifiers
    """
    
    def __init__(self):
        self.rule_based = ImprovedRuleBasedClassifier()
        self.ensemble = EnsembleClassifier()
        
        # Initialize ALBERT models if available
        self.domain_adapted = None
        self.fine_tuned = None
        
        if TRANSFORMERS_AVAILABLE:
            try:
                self.domain_adapted = AlbertDomainAdapter()
                print("✅ Domain-adapted ALBERT loaded")
            except Exception as e:
                print(f"⚠️ Could not load domain-adapted ALBERT: {e}")
            
            try:
                self.fine_tuned = FineTunedAlbertClassifier()
                print("✅ Fine-tuned ALBERT loaded")
            except Exception as e:
                print(f"⚠️ Could not load fine-tuned ALBERT: {e}")
    
    def get_comprehensive_test_cases(self) -> List[Dict[str, str]]:
        """Get comprehensive test cases covering all intents"""
        return [
            # Greetings
            {"text": "Hello, how can I help you today?", "expected": "greeting"},
            {"text": "Hi there, good morning", "expected": "greeting"},
            {"text": "Hey, what's up?", "expected": "greeting"},
            
            # Goodbyes
            {"text": "Thank you, goodbye", "expected": "goodbye"},
            {"text": "Have a great day, bye", "expected": "goodbye"},
            {"text": "See you later, thanks", "expected": "goodbye"},
            
            # Agent availability
            {"text": "Can I speak to a human agent?", "expected": "agent_availability"},
            {"text": "I need to talk to someone", "expected": "agent_availability"},
            {"text": "Transfer me to customer service", "expected": "agent_availability"},
            {"text": "Connect me with a representative", "expected": "agent_availability"},
            
            # Emergency
            {"text": "This is an emergency!", "expected": "emergency"},
            {"text": "I need immediate help", "expected": "emergency"},
            {"text": "Urgent assistance required", "expected": "emergency"},
            
            # Appointment booking
            {"text": "I need to schedule an appointment", "expected": "appointment_booking"},
            {"text": "Can I book a meeting?", "expected": "appointment_booking"},
            {"text": "I want to make a reservation", "expected": "appointment_booking"},
            
            # Message taking
            {"text": "Can you take a message?", "expected": "message_taking"},
            {"text": "I want to leave a voicemail", "expected": "message_taking"},
            {"text": "Please tell them I called", "expected": "message_taking"},
            
            # Technical support
            {"text": "My computer isn't working", "expected": "technical_support"},
            {"text": "I need technical help", "expected": "technical_support"},
            {"text": "Help me reset my password", "expected": "technical_support"},
            
            # Complaints
            {"text": "I have a complaint", "expected": "complaint"},
            {"text": "I'm not satisfied with the service", "expected": "complaint"},
            {"text": "This is unacceptable", "expected": "complaint"},
            
            # Information requests
            {"text": "What are your hours?", "expected": "information_request"},
            {"text": "Can you give me information about your services?", "expected": "information_request"},
            {"text": "Tell me about your company", "expected": "information_request"},
            
            # Transfer requests
            {"text": "Transfer me to billing", "expected": "transfer_request"},
            {"text": "Can you connect me to the manager?", "expected": "transfer_request"},
            {"text": "I need to speak to accounting", "expected": "transfer_request"},
            
            # Billing support
            {"text": "I have a question about my bill", "expected": "billing_support"},
            {"text": "There's an error in my invoice", "expected": "billing_support"},
            {"text": "I need help with payment", "expected": "billing_support"},
            
            # Account support
            {"text": "I need to update my account", "expected": "account_support"},
            {"text": "Can you help me change my password?", "expected": "account_support"},
            {"text": "I want to modify my profile", "expected": "account_support"},
            
            # Feedback
            {"text": "I want to give feedback", "expected": "feedback"},
            {"text": "Here's my review of your service", "expected": "feedback"},
            {"text": "I'd like to share my experience", "expected": "feedback"},
        ]
    
    def evaluate_classifier(self, classifier, classifier_name: str, test_cases: List[Dict[str, str]]) -> Dict[str, Any]:
        """Evaluate a single classifier"""
        print(f"\n📊 Evaluating {classifier_name}...")
        
        results = []
        correct = 0
        total_time = 0
        
        for test_case in test_cases:
            if classifier_name == "domain_adapted_albert":
                result = classifier.classify_intent_with_mapping(test_case['text'])
            else:
                result = classifier.classify_intent(test_case['text'])
            
            predicted = result['intent']
            expected = test_case['expected']
            confidence = result.get('confidence', 0.0)
            inference_time = result.get('inference_time_ms', 0.0)
            
            is_correct = predicted == expected
            if is_correct:
                correct += 1
            
            total_time += inference_time
            
            results.append({
                'text': test_case['text'],
                'expected': expected,
                'predicted': predicted,
                'confidence': confidence,
                'inference_time_ms': inference_time,
                'correct': is_correct
            })
            
            status = "✅" if is_correct else "❌"
            print(f"{status} {test_case['text'][:50]:<50} → {predicted:<20} ({confidence:.2f})")
        
        accuracy = correct / len(test_cases)
        avg_time = total_time / len(test_cases)
        
        print(f"\n🎯 {classifier_name} Results:")
        print(f"   Accuracy: {accuracy*100:.1f}% ({correct}/{len(test_cases)})")
        print(f"   Avg Time: {avg_time:.1f}ms")
        
        return {
            'classifier': classifier_name,
            'accuracy': accuracy,
            'correct': correct,
            'total': len(test_cases),
            'avg_inference_time_ms': avg_time,
            'results': results
        }
    
    def run_comprehensive_evaluation(self):
        """Run comprehensive evaluation of all classifiers"""
        print("🔬 COMPREHENSIVE ALBERT EVALUATION")
        print("=" * 60)
        
        test_cases = self.get_comprehensive_test_cases()
        print(f"📝 Testing with {len(test_cases)} test cases")
        
        all_results = {}
        
        # Evaluate rule-based classifier
        all_results['rule_based'] = self.evaluate_classifier(
            self.rule_based, "rule_based", test_cases
        )
        
        # Evaluate ensemble classifier
        all_results['ensemble'] = self.evaluate_classifier(
            self.ensemble, "ensemble", test_cases
        )
        
        # Evaluate domain-adapted ALBERT if available
        if self.domain_adapted:
            all_results['domain_adapted_albert'] = self.evaluate_classifier(
                self.domain_adapted, "domain_adapted_albert", test_cases
            )
        
        # Evaluate fine-tuned ALBERT if available
        if self.fine_tuned:
            all_results['fine_tuned_albert'] = self.evaluate_classifier(
                self.fine_tuned, "fine_tuned_albert", test_cases
            )
        
        # Summary comparison
        print("\n🏆 FINAL COMPARISON")
        print("=" * 60)
        
        sorted_results = sorted(
            all_results.items(), 
            key=lambda x: x[1]['accuracy'], 
            reverse=True
        )
        
        for i, (name, result) in enumerate(sorted_results):
            rank = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"{i+1}."
            print(f"{rank} {name:<25} {result['accuracy']*100:>6.1f}% accuracy, {result['avg_inference_time_ms']:>6.1f}ms avg time")
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"evaluation_results/comprehensive_albert_evaluation_{timestamp}.json"
        
        os.makedirs("evaluation_results", exist_ok=True)
        with open(results_file, 'w') as f:
            json.dump({
                'timestamp': timestamp,
                'test_cases_count': len(test_cases),
                'results': all_results,
                'ranking': [(name, result['accuracy']) for name, result in sorted_results]
            }, f, indent=2)
        
        print(f"\n💾 Results saved to {results_file}")
        
        # Recommendations
        print("\n💡 RECOMMENDATIONS")
        print("=" * 60)
        
        best_classifier = sorted_results[0]
        best_name = best_classifier[0]
        best_accuracy = best_classifier[1]['accuracy']
        best_time = best_classifier[1]['avg_inference_time_ms']
        
        if best_accuracy > 0.8:
            print(f"✅ {best_name} shows excellent performance ({best_accuracy*100:.1f}% accuracy)")
            print(f"🚀 Recommended for production deployment")
        elif best_accuracy > 0.6:
            print(f"⚠️ {best_name} shows moderate performance ({best_accuracy*100:.1f}% accuracy)")
            print(f"🔧 Consider further optimization or ensemble approach")
        else:
            print(f"❌ All classifiers show poor performance (best: {best_accuracy*100:.1f}%)")
            print(f"🔄 Recommend collecting more training data and retraining")
        
        if best_time < 10:
            print(f"⚡ Excellent inference speed ({best_time:.1f}ms)")
        elif best_time < 100:
            print(f"🐌 Moderate inference speed ({best_time:.1f}ms)")
        else:
            print(f"🐢 Slow inference speed ({best_time:.1f}ms) - consider optimization")
        
        return all_results

def main():
    """Main function"""
    evaluator = ComprehensiveAlbertEvaluator()
    results = evaluator.run_comprehensive_evaluation()
    
    print("\n🎉 Evaluation complete!")
    print("Check the results file for detailed analysis.")

if __name__ == "__main__":
    main()