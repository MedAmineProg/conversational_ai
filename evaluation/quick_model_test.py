import os
import sys
import json
import time
from typing import Dict, List, Tuple
from collections import Counter

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.nlu.optimized_transformer_classifier import OptimizedTransformerClassifier
from evaluation.improved_classifiers import ImprovedRuleBasedClassifier

class QuickModelTester:
    """Quick testing of different models for immediate feedback"""
    
    def __init__(self):
        self.test_samples = [
            {"text": "Hello, how are you today?", "intent": "greeting"},
            {"text": "Can I leave a message for John?", "intent": "message_taking"},
            {"text": "What are your business hours?", "intent": "information_request"},
            {"text": "I need technical support", "intent": "technical_support"},
            {"text": "I'd like to schedule an appointment", "intent": "appointment_booking"},
            {"text": "Goodbye, have a great day", "intent": "greeting"},
            {"text": "Please tell them I called", "intent": "message_taking"},
            {"text": "Where are you located?", "intent": "information_request"},
            {"text": "Something is not working", "intent": "technical_support"},
            {"text": "Can I book a meeting?", "intent": "appointment_booking"},
            {"text": "I have a question about your services", "intent": "information_request"},
            {"text": "Can you help me with a problem?", "intent": "technical_support"},
            {"text": "I want to make a complaint", "intent": "technical_support"},
            {"text": "When are you available?", "intent": "appointment_booking"},
            {"text": "Hi there, good morning", "intent": "greeting"}
        ]
    
    def test_rule_based_classifier(self) -> Dict[str, float]:
        """Test the rule-based classifier"""
        print("🔧 Testing Rule-Based Classifier...")
        
        try:
            classifier = ImprovedRuleBasedClassifier()
            
            correct = 0
            total = len(self.test_samples)
            predictions = []
            
            start_time = time.time()
            
            for sample in self.test_samples:
                # Use the simple method that returns tuple
                predicted_intent, confidence = classifier.classify_intent_simple(sample['text'])
                
                predictions.append({
                    'text': sample['text'],
                    'true_intent': sample['intent'],
                    'predicted_intent': predicted_intent,
                    'confidence': confidence
                })
                
                if predicted_intent == sample['intent']:
                    correct += 1
            
            end_time = time.time()
            
            accuracy = correct / total
            avg_time = (end_time - start_time) / total
            
            print(f"✅ Rule-Based Accuracy: {accuracy:.3f} ({correct}/{total})")
            print(f"⚡ Average inference time: {avg_time*1000:.2f}ms")
            
            return {
                'accuracy': accuracy,
                'correct': correct,
                'total': total,
                'avg_inference_time': avg_time,
                'predictions': predictions
            }
            
        except Exception as e:
            print(f"❌ Error testing rule-based classifier: {e}")
            return {'error': str(e)}
    
    def test_transformer_model(self, model_name: str) -> Dict[str, float]:
        """Test a specific transformer model"""
        print(f"🤖 Testing Transformer Model: {model_name}...")
        
        try:
            classifier = OptimizedTransformerClassifier(
                model_name=model_name,
                confidence_threshold=0.3  # Lower threshold for testing
            )
            
            correct = 0
            total = len(self.test_samples)
            predictions = []
            
            start_time = time.time()
            
            for sample in self.test_samples:
                predicted_intent, confidence = classifier.classify_text(sample['text'])
                predictions.append({
                    'text': sample['text'],
                    'true_intent': sample['intent'],
                    'predicted_intent': predicted_intent,
                    'confidence': confidence
                })
                
                if predicted_intent == sample['intent']:
                    correct += 1
            
            end_time = time.time()
            
            accuracy = correct / total
            avg_time = (end_time - start_time) / total
            
            print(f"✅ {model_name} Accuracy: {accuracy:.3f} ({correct}/{total})")
            print(f"⚡ Average inference time: {avg_time*1000:.2f}ms")
            
            return {
                'model_name': model_name,
                'accuracy': accuracy,
                'correct': correct,
                'total': total,
                'avg_inference_time': avg_time,
                'predictions': predictions
            }
            
        except Exception as e:
            print(f"❌ Error testing {model_name}: {e}")
            return {'model_name': model_name, 'error': str(e)}
    
    def test_ensemble_approach(self, transformer_model: str = "distilbert-base-uncased") -> Dict[str, float]:
        """Test ensemble of rule-based + transformer"""
        print(f"🤝 Testing Ensemble Approach (Rule-based + {transformer_model})...")
        
        try:
            rule_classifier = ImprovedRuleBasedClassifier()
            transformer_classifier = OptimizedTransformerClassifier(
                model_name=transformer_model,
                confidence_threshold=0.3
            )
            
            correct = 0
            total = len(self.test_samples)
            predictions = []
            
            start_time = time.time()
            
            for sample in self.test_samples:
                # Get predictions from both classifiers
                rule_intent, rule_conf = rule_classifier.classify_intent_simple(sample['text'])
                
                trans_intent, trans_conf = transformer_classifier.classify_text(sample['text'])
                
                # Ensemble logic: use transformer if high confidence, otherwise rule-based
                if trans_conf > 0.6:
                    final_intent = trans_intent
                    final_conf = trans_conf
                    method = "transformer"
                elif rule_conf > 0.5:
                    final_intent = rule_intent
                    final_conf = rule_conf
                    method = "rule_based"
                else:
                    # Default to transformer
                    final_intent = trans_intent
                    final_conf = trans_conf
                    method = "transformer_default"
                
                predictions.append({
                    'text': sample['text'],
                    'true_intent': sample['intent'],
                    'predicted_intent': final_intent,
                    'confidence': final_conf,
                    'method_used': method,
                    'rule_prediction': rule_intent,
                    'rule_confidence': rule_conf,
                    'transformer_prediction': trans_intent,
                    'transformer_confidence': trans_conf
                })
                
                if final_intent == sample['intent']:
                    correct += 1
            
            end_time = time.time()
            
            accuracy = correct / total
            avg_time = (end_time - start_time) / total
            
            # Count method usage
            method_counts = Counter([p['method_used'] for p in predictions])
            
            print(f"✅ Ensemble Accuracy: {accuracy:.3f} ({correct}/{total})")
            print(f"⚡ Average inference time: {avg_time*1000:.2f}ms")
            print(f"📊 Method usage: {dict(method_counts)}")
            
            return {
                'accuracy': accuracy,
                'correct': correct,
                'total': total,
                'avg_inference_time': avg_time,
                'method_counts': dict(method_counts),
                'predictions': predictions
            }
            
        except Exception as e:
            print(f"❌ Error testing ensemble: {e}")
            return {'error': str(e)}
    
    def run_quick_comparison(self) -> Dict[str, any]:
        """Run quick comparison of all approaches"""
        print("🚀 Running Quick Model Comparison")
        print("=" * 50)
        
        results = {}
        
        # Test rule-based classifier
        print("\n1. Rule-Based Classifier")
        print("-" * 30)
        results['rule_based'] = self.test_rule_based_classifier()
        
        # Test lightweight transformer models
        models_to_test = [
            "distilbert-base-uncased",
            # "roberta-base",  # Comment out for faster testing
            # "microsoft/deberta-v3-base"  # Comment out for faster testing
        ]
        
        results['transformers'] = {}
        
        for model in models_to_test:
            print(f"\n2. Transformer Model: {model}")
            print("-" * 30)
            results['transformers'][model] = self.test_transformer_model(model)
        
        # Test ensemble
        print("\n3. Ensemble Approach")
        print("-" * 30)
        results['ensemble'] = self.test_ensemble_approach()
        
        # Summary
        print("\n📊 QUICK COMPARISON SUMMARY")
        print("=" * 50)
        
        if 'error' not in results['rule_based']:
            print(f"Rule-Based:     {results['rule_based']['accuracy']:.3f} accuracy")
        
        for model, result in results['transformers'].items():
            if 'error' not in result:
                print(f"{model}: {result['accuracy']:.3f} accuracy")
        
        if 'error' not in results['ensemble']:
            print(f"Ensemble:       {results['ensemble']['accuracy']:.3f} accuracy")
        
        return results
    
    def save_results(self, results: Dict[str, any]) -> str:
        """Save test results to file"""
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        results_file = f"quick_model_test_results_{timestamp}.json"
        
        results_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                   'evaluation_results', results_file)
        
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Results saved to: {results_path}")
        return results_path

def main():
    """Main function"""
    tester = QuickModelTester()
    results = tester.run_quick_comparison()
    tester.save_results(results)

if __name__ == "__main__":
    main()