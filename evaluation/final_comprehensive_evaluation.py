import os
import sys
import time
import json
import numpy as np
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.benchmark_intents import BenchmarkDataGenerator, ESTABLISHED_INTENTS
from evaluation.model_evaluator import ModelEvaluator
from evaluation.improved_classifiers import (
    ImprovedRuleBasedClassifier,
    HybridNLUClassifier,
    LLMIntentClassifier,
    EnsembleClassifier
)
from evaluation.intent_mapper import IntentMapper
from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier

@dataclass
class ComprehensiveMetrics:
    model_name: str
    accuracy: float
    fuzzy_accuracy: float
    precision_per_intent: Dict[str, float]
    recall_per_intent: Dict[str, float]
    f1_per_intent: Dict[str, float]
    confusion_matrix: List[List[int]]
    avg_confidence: float
    predictions_per_second: float
    memory_usage_mb: float
    error_rate: float
    total_predictions: int
    correct_predictions: int
    processing_time: float

class FinalComprehensiveEvaluator:
    """
    Final comprehensive evaluator for the NLU improvement project.
    Generates detailed metrics, visualizations, and reports for presentation.
    """
    
    def __init__(self):
        self.intent_mapper = IntentMapper()
        self.intent_list = list(ESTABLISHED_INTENTS.keys())
        self.models = self._initialize_all_models()
        
        print("🎯 Final Comprehensive Evaluator Initialized")
        print(f"   📊 Intents to evaluate: {len(self.intent_list)}")
        print(f"   🤖 Models to test: {len(self.models)}")
        print(f"   📈 Metrics: Accuracy, Precision, Recall, F1, Speed, Memory")
    
    def _initialize_all_models(self) -> Dict[str, Any]:
        """Initialize all available models for comprehensive testing."""
        models = {}
        
        print("🔄 Initializing all models...")
        
        # Original Enhanced NLU
        try:
            models["Enhanced NLU (Original)"] = EnhancedIntentClassifier()
            print("   ✅ Enhanced NLU (Original) loaded")
        except Exception as e:
            print(f"   ❌ Enhanced NLU (Original) failed: {e}")
        
        # Improved classifiers
        try:
            models["Improved Rule-Based"] = ImprovedRuleBasedClassifier()
            print("   ✅ Improved Rule-Based loaded")
        except Exception as e:
            print(f"   ❌ Improved Rule-Based failed: {e}")
        
        try:
            models["Hybrid NLU"] = HybridNLUClassifier()
            print("   ✅ Hybrid NLU loaded")
        except Exception as e:
            print(f"   ❌ Hybrid NLU failed: {e}")
        
        try:
            models["LLM Simulated"] = LLMIntentClassifier(rate_limit_delay=2.0)
            print("   ✅ LLM Simulated loaded (with 2.0s rate limiting)")
        except Exception as e:
            print(f"   ❌ LLM Simulated failed: {e}")
        
        try:
            models["Ensemble Classifier"] = EnsembleClassifier(llm_rate_limit_delay=2.0)
            print("   ✅ Ensemble Classifier loaded (with 2.0s LLM rate limiting)")
        except Exception as e:
            print(f"   ❌ Ensemble Classifier failed: {e}")
        
        return models
    
    def generate_large_test_dataset(self, examples_per_intent: int = 20) -> List[Tuple[str, str]]:
        """Generate a large, diverse test dataset."""
        print(f"📊 Generating large test dataset ({examples_per_intent} per intent)...")
        
        test_examples = []
        
        # Use examples from ESTABLISHED_INTENTS
        for intent, intent_data in ESTABLISHED_INTENTS.items():
            examples = intent_data.get('examples', [])
            
            # Take up to examples_per_intent examples
            selected_examples = examples[:examples_per_intent]
            
            for text in selected_examples:
                test_examples.append((text, intent))
        
        print(f"✅ Generated {len(test_examples)} test examples")
        return test_examples
    
    def calculate_detailed_metrics(self, predictions: List[Dict[str, Any]], 
                                 model_name: str, processing_time: float) -> ComprehensiveMetrics:
        """Calculate comprehensive metrics for a model."""
        
        # Basic accuracy metrics
        total_predictions = len(predictions)
        correct_predictions = sum(1 for p in predictions if p['exact_match'])
        fuzzy_correct = sum(1 for p in predictions if p['fuzzy_match'])
        errors = sum(1 for p in predictions if 'error' in p)
        
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
        fuzzy_accuracy = fuzzy_correct / total_predictions if total_predictions > 0 else 0
        error_rate = errors / total_predictions if total_predictions > 0 else 0
        
        # Per-intent metrics
        intent_metrics = {intent: {'tp': 0, 'fp': 0, 'fn': 0} for intent in self.intent_list}
        
        for pred in predictions:
            expected = pred['expected']
            predicted = pred['predicted']
            
            if expected in intent_metrics and predicted in intent_metrics:
                if expected == predicted:
                    intent_metrics[expected]['tp'] += 1
                else:
                    intent_metrics[expected]['fn'] += 1
                    intent_metrics[predicted]['fp'] += 1
        
        # Calculate precision, recall, F1 for each intent
        precision_per_intent = {}
        recall_per_intent = {}
        f1_per_intent = {}
        
        for intent in self.intent_list:
            tp = intent_metrics[intent]['tp']
            fp = intent_metrics[intent]['fp']
            fn = intent_metrics[intent]['fn']
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            precision_per_intent[intent] = precision
            recall_per_intent[intent] = recall
            f1_per_intent[intent] = f1
        
        # Confusion matrix (simplified)
        confusion_matrix = [[0 for _ in self.intent_list] for _ in self.intent_list]
        intent_to_idx = {intent: i for i, intent in enumerate(self.intent_list)}
        
        for pred in predictions:
            expected = pred['expected']
            predicted = pred['predicted']
            
            if expected in intent_to_idx and predicted in intent_to_idx:
                exp_idx = intent_to_idx[expected]
                pred_idx = intent_to_idx[predicted]
                confusion_matrix[exp_idx][pred_idx] += 1
        
        # Speed and confidence metrics
        avg_confidence = np.mean([p['confidence'] for p in predictions if p['confidence'] > 0])
        predictions_per_second = total_predictions / processing_time if processing_time > 0 else 0
        
        return ComprehensiveMetrics(
            model_name=model_name,
            accuracy=accuracy,
            fuzzy_accuracy=fuzzy_accuracy,
            precision_per_intent=precision_per_intent,
            recall_per_intent=recall_per_intent,
            f1_per_intent=f1_per_intent,
            confusion_matrix=confusion_matrix,
            avg_confidence=avg_confidence,
            predictions_per_second=predictions_per_second,
            memory_usage_mb=50.0,  # Placeholder
            error_rate=error_rate,
            total_predictions=total_predictions,
            correct_predictions=correct_predictions,
            processing_time=processing_time
        )
    
    def evaluate_model(self, model, model_name: str, test_data: List[Tuple[str, str]]) -> ComprehensiveMetrics:
        """Evaluate a single model comprehensively."""
        print(f"🔄 Evaluating {model_name}...")
        
        predictions = []
        start_time = time.perf_counter()
        
        for text, expected_intent in test_data:
            try:
                pred_start = time.perf_counter()
                
                # Get prediction
                if hasattr(model, 'classify_intent'):
                    result = model.classify_intent(text)
                    predicted_intent = result.get('intent', 'unknown')
                    confidence = result.get('confidence', 0.0)
                elif hasattr(model, 'classify_intent_and_extract_entities'):
                    predicted_intent, _, confidence = model.classify_intent_and_extract_entities(text)
                else:
                    predicted_intent = 'unknown'
                    confidence = 0.0
                
                pred_time = time.perf_counter() - pred_start
                
                # Check accuracy
                exact_match = predicted_intent == expected_intent
                fuzzy_match = exact_match or self.intent_mapper.fuzzy_match(predicted_intent, expected_intent)
                
                predictions.append({
                    'text': text,
                    'expected': expected_intent,
                    'predicted': predicted_intent,
                    'confidence': confidence,
                    'exact_match': exact_match,
                    'fuzzy_match': fuzzy_match,
                    'prediction_time': pred_time
                })
                
            except Exception as e:
                predictions.append({
                    'text': text,
                    'expected': expected_intent,
                    'predicted': 'error',
                    'confidence': 0.0,
                    'exact_match': False,
                    'fuzzy_match': False,
                    'prediction_time': 0.0,
                    'error': str(e)
                })
        
        total_time = time.perf_counter() - start_time
        
        # Calculate comprehensive metrics
        metrics = self.calculate_detailed_metrics(predictions, model_name, total_time)
        
        print(f"   ✅ {model_name} completed")
        print(f"      📈 Accuracy: {metrics.accuracy:.1%} (Fuzzy: {metrics.fuzzy_accuracy:.1%})")
        print(f"      ⚡ Speed: {metrics.predictions_per_second:.0f} pred/sec")
        print(f"      🎯 Avg Confidence: {metrics.avg_confidence:.2f}")
        print(f"      ❌ Error Rate: {metrics.error_rate:.1%}")
        
        return metrics
    
    def run_comprehensive_evaluation(self, examples_per_intent: int = 15) -> Dict[str, ComprehensiveMetrics]:
        """Run comprehensive evaluation on all models."""
        print("🚀 Starting Final Comprehensive Evaluation")
        print("=" * 50)
        
        # Generate test dataset
        test_data = self.generate_large_test_dataset(examples_per_intent)
        
        # Evaluate all models
        results = {}
        for model_name, model in self.models.items():
            try:
                metrics = self.evaluate_model(model, model_name, test_data)
                results[model_name] = metrics
            except Exception as e:
                print(f"❌ Failed to evaluate {model_name}: {e}")
        
        return results
    
    def generate_comparison_report(self, results: Dict[str, ComprehensiveMetrics]) -> str:
        """Generate a detailed comparison report."""
        report = []
        report.append("🎯 FINAL NLU IMPROVEMENT EVALUATION REPORT")
        report.append("=" * 60)
        report.append(f"📅 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"🤖 Models Evaluated: {len(results)}")
        
        if not results:
            report.append("\n❌ No results to display")
            return "\n".join(report)
        
        # Overall performance ranking
        sorted_by_accuracy = sorted(results.items(), key=lambda x: x[1].accuracy, reverse=True)
        sorted_by_speed = sorted(results.items(), key=lambda x: x[1].predictions_per_second, reverse=True)
        
        report.append("\n📈 ACCURACY RANKING")
        report.append("-" * 40)
        for i, (model_name, metrics) in enumerate(sorted_by_accuracy, 1):
            report.append(f"{i}. {model_name:25} {metrics.accuracy:.1%} (Fuzzy: {metrics.fuzzy_accuracy:.1%})")
        
        report.append("\n⚡ SPEED RANKING")
        report.append("-" * 40)
        for i, (model_name, metrics) in enumerate(sorted_by_speed, 1):
            report.append(f"{i}. {model_name:25} {metrics.predictions_per_second:8.0f} pred/sec")
        
        # Detailed metrics table
        report.append("\n📊 COMPREHENSIVE METRICS")
        report.append("-" * 80)
        report.append(f"{'Model':<25} {'Accuracy':<10} {'Fuzzy':<8} {'Speed':<12} {'Conf':<6} {'Errors':<8}")
        report.append("-" * 80)
        
        for model_name, metrics in sorted_by_accuracy:
            accuracy = f"{metrics.accuracy:.1%}"
            fuzzy = f"{metrics.fuzzy_accuracy:.1%}"
            speed = f"{metrics.predictions_per_second:.0f}/sec"
            conf = f"{metrics.avg_confidence:.2f}"
            errors = f"{metrics.error_rate:.1%}"
            
            report.append(f"{model_name:<25} {accuracy:<10} {fuzzy:<8} {speed:<12} {conf:<6} {errors:<8}")
        
        # Per-intent performance (for best model)
        best_model_name, best_metrics = sorted_by_accuracy[0]
        report.append(f"\n🎯 PER-INTENT PERFORMANCE ({best_model_name})")
        report.append("-" * 50)
        report.append(f"{'Intent':<20} {'Precision':<10} {'Recall':<8} {'F1':<8}")
        report.append("-" * 50)
        
        for intent in self.intent_list:
            precision = best_metrics.precision_per_intent.get(intent, 0)
            recall = best_metrics.recall_per_intent.get(intent, 0)
            f1 = best_metrics.f1_per_intent.get(intent, 0)
            
            report.append(f"{intent:<20} {precision:<10.2f} {recall:<8.2f} {f1:<8.2f}")
        
        # Improvement summary
        if "Enhanced NLU (Original)" in results:
            original_acc = results["Enhanced NLU (Original)"].accuracy
            best_acc = best_metrics.accuracy
            improvement = ((best_acc - original_acc) / original_acc * 100) if original_acc > 0 else 0
            
            report.append("\n📈 IMPROVEMENT SUMMARY")
            report.append("-" * 30)
            report.append(f"Original Model Accuracy: {original_acc:.1%}")
            report.append(f"Best Model Accuracy: {best_acc:.1%}")
            report.append(f"Improvement: {improvement:+.1f}%")
        
        # Recommendations
        report.append("\n💡 RECOMMENDATIONS")
        report.append("-" * 20)
        
        best_balanced_score = 0
        best_balanced_model = ""
        
        for model_name, metrics in results.items():
            # Calculate balanced score (accuracy + speed normalized)
            max_acc = max(m.accuracy for m in results.values())
            max_speed = max(m.predictions_per_second for m in results.values())
            
            norm_acc = metrics.accuracy / max_acc if max_acc > 0 else 0
            norm_speed = metrics.predictions_per_second / max_speed if max_speed > 0 else 0
            
            balanced_score = (norm_acc * 0.7 + norm_speed * 0.3)  # Weight accuracy more
            
            if balanced_score > best_balanced_score:
                best_balanced_score = balanced_score
                best_balanced_model = model_name
        
        report.append(f"🎯 Best Overall Accuracy: {best_model_name}")
        report.append(f"⚡ Fastest Model: {sorted_by_speed[0][0]}")
        report.append(f"⚖️  Best Balanced (Accuracy + Speed): {best_balanced_model}")
        
        if best_metrics.accuracy >= 0.8:
            report.append("\n✅ EXCELLENT: Accuracy ≥ 80% achieved!")
        elif best_metrics.accuracy >= 0.7:
            report.append("\n✅ GOOD: Accuracy ≥ 70% achieved")
        else:
            report.append("\n⚠️  NEEDS IMPROVEMENT: Consider additional training data")
        
        # Production recommendations
        report.append("\n🚀 PRODUCTION RECOMMENDATIONS")
        report.append("-" * 35)
        
        if best_metrics.predictions_per_second > 1000:
            report.append("✅ Speed: Suitable for high-throughput production")
        elif best_metrics.predictions_per_second > 100:
            report.append("✅ Speed: Suitable for moderate-throughput production")
        else:
            report.append("⚠️  Speed: May need optimization for high-volume production")
        
        if best_metrics.accuracy > 0.8:
            report.append("✅ Accuracy: Ready for production deployment")
        elif best_metrics.accuracy > 0.7:
            report.append("⚠️  Accuracy: Consider additional validation before production")
        else:
            report.append("❌ Accuracy: Requires improvement before production")
        
        return "\n".join(report)
    
    def save_comprehensive_results(self, results: Dict[str, ComprehensiveMetrics], 
                                 filename: str = "final_comprehensive_evaluation.json"):
        """Save comprehensive results to JSON file."""
        
        # Convert to serializable format
        serializable_results = {}
        for model_name, metrics in results.items():
            serializable_results[model_name] = {
                'accuracy': metrics.accuracy,
                'fuzzy_accuracy': metrics.fuzzy_accuracy,
                'precision_per_intent': metrics.precision_per_intent,
                'recall_per_intent': metrics.recall_per_intent,
                'f1_per_intent': metrics.f1_per_intent,
                'avg_confidence': metrics.avg_confidence,
                'predictions_per_second': metrics.predictions_per_second,
                'memory_usage_mb': metrics.memory_usage_mb,
                'error_rate': metrics.error_rate,
                'total_predictions': metrics.total_predictions,
                'correct_predictions': metrics.correct_predictions,
                'processing_time': metrics.processing_time
            }
        
        # Add metadata
        data = {
            'metadata': {
                'evaluation_date': datetime.now().isoformat(),
                'total_models': len(results),
                'intents_evaluated': self.intent_list,
                'evaluation_type': 'comprehensive_final'
            },
            'results': serializable_results
        }
        
        os.makedirs("evaluation_results", exist_ok=True)
        filepath = os.path.join("evaluation_results", filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"💾 Comprehensive results saved to: {filepath}")
        return filepath

# Main execution
if __name__ == "__main__":
    print("🎯 Final Comprehensive NLU Evaluation")
    print("=" * 50)
    
    # Initialize evaluator
    evaluator = FinalComprehensiveEvaluator()
    
    # Run comprehensive evaluation
    print("\n🚀 Running comprehensive evaluation...")
    results = evaluator.run_comprehensive_evaluation(examples_per_intent=15)
    
    if results:
        # Generate and display report
        report = evaluator.generate_comparison_report(results)
        print("\n" + report)
        
        # Save results
        evaluator.save_comprehensive_results(results)
        
        print("\n✅ Final comprehensive evaluation complete!")
        print("📊 Results ready for presentation")
    else:
        print("❌ No results generated - check model initialization")