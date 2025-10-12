import os
import sys
import time
import json
import argparse
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.model_evaluator import ModelEvaluator
from evaluation.benchmark_intents import BenchmarkDataGenerator, ESTABLISHED_INTENTS
from evaluation.intent_mapper import IntentMapper
from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier
from evaluation.improved_classifiers import (
    ImprovedRuleBasedClassifier,
    HybridNLUClassifier,
    LLMIntentClassifier,
    EnsembleClassifier
)

@dataclass
class ModelResult:
    """Results for a single model evaluation."""
    name: str
    accuracy: float
    fuzzy_accuracy: float
    avg_response_time: float
    memory_usage: float
    confidence_score: float
    detailed_metrics: Dict[str, Any]
    predictions: List[Dict[str, Any]]

class RuleBasedClassifier:
    """
    Simple rule-based intent classifier for comparison.
    Uses keyword matching and pattern recognition.
    """
    
    def __init__(self):
        self.intent_keywords = {
            "greeting": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening", "greetings"],
            "goodbye": ["goodbye", "bye", "see you", "farewell", "take care", "later", "thanks bye"],
            "agent_availability": ["speak to", "talk to", "agent", "representative", "human", "person", "someone"],
            "appointment_booking": ["appointment", "schedule", "book", "meeting", "reservation", "visit"],
            "message_taking": ["message", "voicemail", "tell them", "let them know", "pass along"],
            "information_request": ["hours", "open", "address", "location", "price", "cost", "information", "question"],
            "complaint": ["complaint", "problem", "issue", "disappointed", "unsatisfied", "terrible", "awful"],
            "transfer_request": ["transfer", "connect", "department", "billing", "sales", "support"],
            "technical_support": ["technical", "tech", "error", "bug", "not working", "broken", "help with"],
            "emergency": ["emergency", "urgent", "immediate", "critical", "help now", "asap"]
        }
        self.intent_mapper = IntentMapper()
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Classify intent using keyword matching."""
        text_lower = text.lower()
        intent_scores = {}
        
        # Calculate scores for each intent
        for intent, keywords in self.intent_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    # Give higher score for exact matches
                    if keyword == text_lower.strip():
                        score += 2
                    else:
                        score += 1
            
            if score > 0:
                intent_scores[intent] = score / len(keywords)  # Normalize by keyword count
        
        # Return highest scoring intent or default
        if intent_scores:
            best_intent = max(intent_scores, key=intent_scores.get)
            confidence = min(intent_scores[best_intent], 1.0)  # Cap at 1.0
        else:
            best_intent = "information_request"  # Default intent
            confidence = 0.1
        
        return {
            'intent': best_intent,
            'confidence': confidence,
            'entities': [],
            'all_scores': intent_scores
        }
    
    def classify_intent_and_extract_entities(self, text: str) -> tuple:
        """Compatibility method for enhanced classifier interface."""
        result = self.classify_intent(text)
        return result['intent'], result['entities'], result['confidence']

class FastKeywordClassifier:
    """
    Ultra-fast keyword-based classifier optimized for speed.
    Uses pre-compiled patterns and minimal processing.
    """
    
    def __init__(self):
        # Pre-compiled keyword sets for O(1) lookup
        self.greeting_words = {"hello", "hi", "hey", "morning", "afternoon", "evening"}
        self.goodbye_words = {"bye", "goodbye", "later", "farewell", "thanks"}
        self.agent_words = {"agent", "person", "human", "someone", "representative"}
        self.appointment_words = {"appointment", "schedule", "book", "meeting"}
        self.message_words = {"message", "voicemail", "tell"}
        self.emergency_words = {"emergency", "urgent", "immediate", "critical"}
        
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Ultra-fast classification using set intersections."""
        words = set(text.lower().split())
        
        # Check for emergency first (highest priority)
        if words & self.emergency_words:
            return {'intent': 'emergency', 'confidence': 0.95, 'entities': []}
        
        # Check other intents in priority order
        if words & self.agent_words:
            return {'intent': 'agent_availability', 'confidence': 0.9, 'entities': []}
        
        if words & self.appointment_words:
            return {'intent': 'appointment_booking', 'confidence': 0.85, 'entities': []}
        
        if words & self.message_words:
            return {'intent': 'message_taking', 'confidence': 0.8, 'entities': []}
        
        if words & self.goodbye_words:
            return {'intent': 'goodbye', 'confidence': 0.85, 'entities': []}
        
        if words & self.greeting_words:
            return {'intent': 'greeting', 'confidence': 0.85, 'entities': []}
        
        # Default to information request
        return {'intent': 'information_request', 'confidence': 0.6, 'entities': []}
    
    def classify_intent_and_extract_entities(self, text: str) -> tuple:
        """Compatibility method."""
        result = self.classify_intent(text)
        return result['intent'], result['entities'], result['confidence']

class MultiModelComparison:
    """
    Comprehensive comparison of multiple NLU models.
    """
    
    def __init__(self, output_dir: str = "evaluation_results"):
        self.output_dir = output_dir
        self.evaluator = ModelEvaluator(output_dir)
        self.intent_mapper = IntentMapper()
        self.results = {}
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
    
    def run_comprehensive_comparison(self, dataset_size: int = 1000, quick_test: bool = False) -> Dict[str, ModelResult]:
        """
        Run comprehensive comparison of all available models.
        
        Args:
            dataset_size: Size of test dataset to generate
            quick_test: If True, run with smaller dataset for speed
            
        Returns:
            Dictionary of model results
        """
        print("🚀 Starting Multi-Model NLU Comparison")
        print("=" * 50)
        
        # Generate comprehensive test dataset
        if quick_test:
            dataset_size = min(dataset_size, 100)
            print(f"📊 Quick test mode: Using {dataset_size} samples")
        else:
            print(f"📊 Generating comprehensive dataset with {dataset_size} samples")
        
        generator = BenchmarkDataGenerator()
        comprehensive_data = generator.generate_comprehensive_dataset()
        
        # Convert to the expected format and limit size if needed
        all_examples = []
        for intent_name, examples in comprehensive_data.items():
            for example in examples:
                all_examples.append((example['text'], example['expected_intent']))
        
        # Limit dataset size if requested
        if len(all_examples) > dataset_size:
            import random
            random.shuffle(all_examples)
            test_data = all_examples[:dataset_size]
        else:
            test_data = all_examples
        
        print(f"✅ Generated {len(test_data)} test samples")
        print(f"📋 Intent distribution: {self._get_intent_distribution(test_data)}")
        
        # Initialize models
        models = [
            ("Enhanced NLU", self._get_enhanced_nlu_model),
            ("Rule-Based Classifier", lambda: RuleBasedClassifier()),
            ("Fast Keyword Classifier", lambda: FastKeywordClassifier()),
            ("Improved Rule-Based", lambda: ImprovedRuleBasedClassifier()),
            ("Hybrid NLU", lambda: HybridNLUClassifier()),
            ("LLM Simulated", lambda: LLMIntentClassifier()),
            ("Ensemble Classifier", lambda: EnsembleClassifier())
        ]
        
        # Test each model
        for model_name, model_factory in models:
            print(f"\n🔄 Testing {model_name}...")
            try:
                model = model_factory()
                result = self._evaluate_single_model(model, model_name, test_data)
                self.results[model_name] = result
                print(f"✅ {model_name} completed")
                print(f"   📈 Accuracy: {result.accuracy:.1%} (Fuzzy: {result.fuzzy_accuracy:.1%})")
                print(f"   ⚡ Speed: {result.avg_response_time:.3f}s")
                print(f"   🧠 Memory: {result.memory_usage:.1f}MB")
            except Exception as e:
                print(f"❌ {model_name} failed: {str(e)}")
                continue
        
        # Generate comparison report
        self._generate_comparison_report()
        
        return self.results
    
    def _get_enhanced_nlu_model(self):
        """Get the enhanced NLU model."""
        return EnhancedIntentClassifier()
    
    def _evaluate_single_model(self, model, model_name: str, test_data: List[tuple]) -> ModelResult:
        """Evaluate a single model."""
        start_time = time.time()
        predictions = []
        response_times = []
        
        # Test predictions
        for text, expected_intent in test_data:
            pred_start = time.time()
            
            try:
                # Try different method signatures
                if hasattr(model, 'classify_intent_and_extract_entities'):
                    intent, entities, confidence = model.classify_intent_and_extract_entities(text)
                    result = {'intent': intent, 'entities': entities, 'confidence': confidence}
                elif hasattr(model, 'classify_intent'):
                    result = model.classify_intent(text)
                    if isinstance(result, str):
                        result = {'intent': result, 'confidence': 0.5, 'entities': []}
                else:
                    result = {'intent': 'information_request', 'confidence': 0.1, 'entities': []}
                
                predictions.append(result)
                response_times.append(time.time() - pred_start)
                
            except Exception as e:
                print(f"⚠️  Error predicting '{text}': {str(e)}")
                predictions.append({'intent': 'information_request', 'confidence': 0.0, 'entities': []})
                response_times.append(0.001)
        
        # Calculate metrics
        correct_exact = 0
        correct_fuzzy = 0
        confidences = []
        
        for i, (text, expected_intent) in enumerate(test_data):
            predicted_intent = predictions[i]['intent']
            confidence = predictions[i].get('confidence', 0.0)
            confidences.append(confidence)
            
            # Exact match
            if predicted_intent == expected_intent:
                correct_exact += 1
                correct_fuzzy += 1
            # Fuzzy match
            elif self.intent_mapper.fuzzy_match_intent(predicted_intent, expected_intent):
                correct_fuzzy += 1
        
        accuracy = correct_exact / len(test_data) if test_data else 0
        fuzzy_accuracy = correct_fuzzy / len(test_data) if test_data else 0
        avg_response_time = np.mean(response_times) if response_times else 0
        avg_confidence = np.mean(confidences) if confidences else 0
        
        # Memory usage (simplified)
        memory_usage = 50.0  # Placeholder - would need actual memory profiling
        
        return ModelResult(
            name=model_name,
            accuracy=accuracy,
            fuzzy_accuracy=fuzzy_accuracy,
            avg_response_time=avg_response_time,
            memory_usage=memory_usage,
            confidence_score=avg_confidence,
            detailed_metrics={
                'exact_matches': correct_exact,
                'fuzzy_matches': correct_fuzzy - correct_exact,
                'total_predictions': len(test_data),
                'response_time_std': np.std(response_times) if response_times else 0,
                'confidence_std': np.std(confidences) if confidences else 0
            },
            predictions=predictions
        )
    
    def _get_intent_distribution(self, test_data: List[tuple]) -> Dict[str, int]:
        """Get distribution of intents in test data."""
        distribution = {}
        for _, intent in test_data:
            distribution[intent] = distribution.get(intent, 0) + 1
        return dict(sorted(distribution.items(), key=lambda x: x[1], reverse=True))
    
    def _generate_comparison_report(self):
        """Generate comprehensive comparison report."""
        if not self.results:
            print("❌ No results to generate report")
            return
        
        print("\n📊 COMPREHENSIVE MODEL COMPARISON REPORT")
        print("=" * 60)
        
        # Summary table
        print("\n📈 PERFORMANCE SUMMARY")
        print("-" * 40)
        print(f"{'Model':<25} {'Accuracy':<12} {'Fuzzy Acc':<12} {'Speed (ms)':<12} {'Confidence':<12}")
        print("-" * 40)
        
        for model_name, result in self.results.items():
            print(f"{model_name:<25} {result.accuracy:<11.1%} {result.fuzzy_accuracy:<11.1%} "
                  f"{result.avg_response_time*1000:<11.1f} {result.confidence_score:<11.2f}")
        
        # Best performers
        print("\n🏆 BEST PERFORMERS")
        print("-" * 30)
        
        best_accuracy = max(self.results.values(), key=lambda x: x.accuracy)
        best_speed = min(self.results.values(), key=lambda x: x.avg_response_time)
        best_fuzzy = max(self.results.values(), key=lambda x: x.fuzzy_accuracy)
        
        print(f"🎯 Best Accuracy: {best_accuracy.name} ({best_accuracy.accuracy:.1%})")
        print(f"🎯 Best Fuzzy Accuracy: {best_fuzzy.name} ({best_fuzzy.fuzzy_accuracy:.1%})")
        print(f"⚡ Fastest: {best_speed.name} ({best_speed.avg_response_time*1000:.1f}ms)")
        
        # Recommendations
        print("\n💡 RECOMMENDATIONS")
        print("-" * 25)
        
        if best_accuracy.accuracy < 0.7:
            print("⚠️  All models show low accuracy (<70%). Consider:")
            print("   • Expanding training data")
            print("   • Improving intent mapping")
            print("   • Adding LLM-based classification")
        
        if best_speed.avg_response_time > 0.1:
            print("⚠️  Response times are slow (>100ms). Consider:")
            print("   • Optimizing model inference")
            print("   • Using faster keyword-based pre-filtering")
            print("   • Implementing model caching")
        
        # Save detailed results
        results_file = os.path.join(self.output_dir, "multi_model_comparison.json")
        self._save_results_to_file(results_file)
        print(f"\n💾 Detailed results saved to: {results_file}")
    
    def _save_results_to_file(self, filepath: str):
        """Save results to JSON file."""
        serializable_results = {}
        
        for model_name, result in self.results.items():
            serializable_results[model_name] = {
                'name': result.name,
                'accuracy': result.accuracy,
                'fuzzy_accuracy': result.fuzzy_accuracy,
                'avg_response_time': result.avg_response_time,
                'memory_usage': result.memory_usage,
                'confidence_score': result.confidence_score,
                'detailed_metrics': result.detailed_metrics,
                'prediction_count': len(result.predictions)
            }
        
        with open(filepath, 'w') as f:
            json.dump({
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'results': serializable_results,
                'summary': {
                    'total_models_tested': len(self.results),
                    'best_accuracy_model': max(self.results.values(), key=lambda x: x.accuracy).name,
                    'fastest_model': min(self.results.values(), key=lambda x: x.avg_response_time).name
                }
            }, f, indent=2)

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description="Multi-Model NLU Comparison")
    parser.add_argument('--dataset-size', type=int, default=1000, help='Size of test dataset')
    parser.add_argument('--quick', action='store_true', help='Run quick test with smaller dataset')
    parser.add_argument('--output-dir', type=str, default='evaluation_results', help='Output directory')
    
    args = parser.parse_args()
    
    # Run comparison
    comparison = MultiModelComparison(args.output_dir)
    results = comparison.run_comprehensive_comparison(
        dataset_size=args.dataset_size,
        quick_test=args.quick
    )
    
    print(f"\n✅ Comparison complete! {len(results)} models tested.")
    print(f"📁 Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()