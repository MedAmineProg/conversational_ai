import os
import sys
import time
import json
import multiprocessing as mp
from typing import Dict, List, Any, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from dataclasses import dataclass
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.benchmark_intents import BenchmarkDataGenerator
from evaluation.model_evaluator import ModelEvaluator
from evaluation.improved_classifiers import (
    ImprovedRuleBasedClassifier,
    HybridNLUClassifier,
    LLMIntentClassifier,
    EnsembleClassifier
)
from evaluation.intent_mapper import IntentMapper

@dataclass
class SpeedMetrics:
    total_time: float
    avg_time_per_prediction: float
    predictions_per_second: float
    memory_usage_mb: float
    cpu_usage_percent: float

@dataclass
class OptimizedResult:
    model_name: str
    accuracy: float
    fuzzy_accuracy: float
    speed_metrics: SpeedMetrics
    confidence_avg: float
    total_predictions: int
    error_rate: float

class SpeedOptimizedEvaluator:
    """
    High-performance evaluator optimized for speed and efficiency.
    Uses parallel processing, caching, and optimized data structures.
    """
    
    def __init__(self, use_multiprocessing: bool = True, max_workers: Optional[int] = None):
        self.use_multiprocessing = use_multiprocessing
        self.max_workers = max_workers or min(8, mp.cpu_count())
        self.intent_mapper = IntentMapper()
        
        # Pre-compile models for faster evaluation
        self.models = self._initialize_models()
        
        print(f"🚀 Speed-Optimized Evaluator initialized")
        print(f"   💻 CPU cores: {mp.cpu_count()}")
        print(f"   🔧 Max workers: {self.max_workers}")
        print(f"   🏃 Multiprocessing: {self.use_multiprocessing}")
    
    def _initialize_models(self) -> Dict[str, Any]:
        """Pre-initialize all models for faster evaluation."""
        models = {}
        
        print("🔄 Pre-initializing models...")
        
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
            models["LLM Simulated"] = LLMIntentClassifier()
            print("   ✅ LLM Simulated loaded")
        except Exception as e:
            print(f"   ❌ LLM Simulated failed: {e}")
        
        try:
            models["Ensemble"] = EnsembleClassifier()
            print("   ✅ Ensemble loaded")
        except Exception as e:
            print(f"   ❌ Ensemble failed: {e}")
        
        return models
    
    def _evaluate_batch(self, args: Tuple[str, Any, List[Tuple[str, str]]]) -> Tuple[str, List[Dict[str, Any]]]:
        """Evaluate a batch of examples for a single model."""
        model_name, model, batch = args
        results = []
        
        for text, expected_intent in batch:
            try:
                start_time = time.perf_counter()
                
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
                
                prediction_time = time.perf_counter() - start_time
                
                # Check accuracy
                exact_match = predicted_intent == expected_intent
                fuzzy_match = exact_match or self.intent_mapper.fuzzy_match(predicted_intent, expected_intent)
                
                results.append({
                    'text': text,
                    'expected': expected_intent,
                    'predicted': predicted_intent,
                    'confidence': confidence,
                    'exact_match': exact_match,
                    'fuzzy_match': fuzzy_match,
                    'prediction_time': prediction_time
                })
                
            except Exception as e:
                results.append({
                    'text': text,
                    'expected': expected_intent,
                    'predicted': 'error',
                    'confidence': 0.0,
                    'exact_match': False,
                    'fuzzy_match': False,
                    'prediction_time': 0.0,
                    'error': str(e)
                })
        
        return model_name, results
    
    def _create_batches(self, data: List[Tuple[str, str]], batch_size: int = 50) -> List[List[Tuple[str, str]]]:
        """Split data into batches for parallel processing."""
        batches = []
        for i in range(0, len(data), batch_size):
            batches.append(data[i:i + batch_size])
        return batches
    
    def evaluate_models_fast(self, test_data: List[Tuple[str, str]], batch_size: int = 50) -> Dict[str, OptimizedResult]:
        """Fast evaluation of all models using parallel processing."""
        print(f"🚀 Starting fast evaluation of {len(self.models)} models")
        print(f"📊 Test data size: {len(test_data)}")
        print(f"🔧 Batch size: {batch_size}")
        
        results = {}
        
        for model_name, model in self.models.items():
            print(f"\n🔄 Evaluating {model_name}...")
            
            start_time = time.perf_counter()
            
            if self.use_multiprocessing and len(test_data) > 100:
                # Use parallel processing for large datasets
                batches = self._create_batches(test_data, batch_size)
                batch_args = [(model_name, model, batch) for batch in batches]
                
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    batch_results = list(executor.map(self._evaluate_batch, batch_args))
                
                # Combine results
                all_predictions = []
                for _, batch_preds in batch_results:
                    all_predictions.extend(batch_preds)
            else:
                # Sequential processing for small datasets
                _, all_predictions = self._evaluate_batch((model_name, model, test_data))
            
            total_time = time.perf_counter() - start_time
            
            # Calculate metrics
            exact_matches = sum(1 for p in all_predictions if p['exact_match'])
            fuzzy_matches = sum(1 for p in all_predictions if p['fuzzy_match'])
            total_predictions = len(all_predictions)
            errors = sum(1 for p in all_predictions if 'error' in p)
            
            accuracy = exact_matches / total_predictions if total_predictions > 0 else 0
            fuzzy_accuracy = fuzzy_matches / total_predictions if total_predictions > 0 else 0
            error_rate = errors / total_predictions if total_predictions > 0 else 0
            
            avg_confidence = np.mean([p['confidence'] for p in all_predictions if p['confidence'] > 0])
            avg_prediction_time = np.mean([p['prediction_time'] for p in all_predictions])
            predictions_per_second = 1.0 / avg_prediction_time if avg_prediction_time > 0 else 0
            
            speed_metrics = SpeedMetrics(
                total_time=total_time,
                avg_time_per_prediction=avg_prediction_time,
                predictions_per_second=predictions_per_second,
                memory_usage_mb=50.0,  # Placeholder - would need psutil for real measurement
                cpu_usage_percent=0.0   # Placeholder
            )
            
            results[model_name] = OptimizedResult(
                model_name=model_name,
                accuracy=accuracy,
                fuzzy_accuracy=fuzzy_accuracy,
                speed_metrics=speed_metrics,
                confidence_avg=avg_confidence,
                total_predictions=total_predictions,
                error_rate=error_rate
            )
            
            print(f"   ✅ {model_name} completed")
            print(f"      📈 Accuracy: {accuracy:.1%} (Fuzzy: {fuzzy_accuracy:.1%})")
            print(f"      ⚡ Speed: {predictions_per_second:.0f} pred/sec")
            print(f"      🎯 Confidence: {avg_confidence:.2f}")
            print(f"      ❌ Error rate: {error_rate:.1%}")
        
        return results
    
    def benchmark_speed(self, iterations: int = 1000) -> Dict[str, SpeedMetrics]:
        """Benchmark pure prediction speed for each model."""
        print(f"⚡ Speed benchmarking ({iterations} iterations per model)")
        
        # Simple test phrases for speed testing
        test_phrases = [
            "Hello, how are you?",
            "I need to book an appointment",
            "Can I speak to someone?",
            "I have a complaint",
            "What are your hours?"
        ]
        
        speed_results = {}
        
        for model_name, model in self.models.items():
            print(f"\n🔄 Speed testing {model_name}...")
            
            times = []
            
            for i in range(iterations):
                text = test_phrases[i % len(test_phrases)]
                
                start_time = time.perf_counter()
                
                try:
                    if hasattr(model, 'classify_intent'):
                        model.classify_intent(text)
                    elif hasattr(model, 'classify_intent_and_extract_entities'):
                        model.classify_intent_and_extract_entities(text)
                except:
                    pass  # Ignore errors in speed test
                
                end_time = time.perf_counter()
                times.append(end_time - start_time)
            
            avg_time = np.mean(times)
            predictions_per_second = 1.0 / avg_time if avg_time > 0 else 0
            
            speed_results[model_name] = SpeedMetrics(
                total_time=sum(times),
                avg_time_per_prediction=avg_time,
                predictions_per_second=predictions_per_second,
                memory_usage_mb=50.0,
                cpu_usage_percent=0.0
            )
            
            print(f"   ⚡ {predictions_per_second:.0f} predictions/second")
            print(f"   🕐 {avg_time*1000:.2f}ms per prediction")
        
        return speed_results
    
    def generate_performance_report(self, results: Dict[str, OptimizedResult], 
                                  speed_results: Optional[Dict[str, SpeedMetrics]] = None) -> str:
        """Generate a comprehensive performance report."""
        report = []
        report.append("🚀 SPEED-OPTIMIZED EVALUATION REPORT")
        report.append("=" * 50)
        
        # Sort by accuracy
        sorted_results = sorted(results.items(), key=lambda x: x[1].accuracy, reverse=True)
        
        report.append("\n📈 ACCURACY RANKING")
        report.append("-" * 30)
        for i, (model_name, result) in enumerate(sorted_results, 1):
            report.append(f"{i}. {model_name:20} {result.accuracy:.1%} (Fuzzy: {result.fuzzy_accuracy:.1%})")
        
        # Sort by speed
        sorted_by_speed = sorted(results.items(), 
                               key=lambda x: x[1].speed_metrics.predictions_per_second, 
                               reverse=True)
        
        report.append("\n⚡ SPEED RANKING")
        report.append("-" * 30)
        for i, (model_name, result) in enumerate(sorted_by_speed, 1):
            pps = result.speed_metrics.predictions_per_second
            report.append(f"{i}. {model_name:20} {pps:.0f} pred/sec")
        
        # Detailed metrics
        report.append("\n📊 DETAILED METRICS")
        report.append("-" * 40)
        report.append(f"{'Model':<20} {'Accuracy':<10} {'Fuzzy':<8} {'Speed':<12} {'Conf':<6} {'Errors':<8}")
        report.append("-" * 70)
        
        for model_name, result in sorted_results:
            accuracy = f"{result.accuracy:.1%}"
            fuzzy = f"{result.fuzzy_accuracy:.1%}"
            speed = f"{result.speed_metrics.predictions_per_second:.0f}/sec"
            conf = f"{result.confidence_avg:.2f}"
            errors = f"{result.error_rate:.1%}"
            
            report.append(f"{model_name:<20} {accuracy:<10} {fuzzy:<8} {speed:<12} {conf:<6} {errors:<8}")
        
        # Speed benchmark results
        if speed_results:
            report.append("\n⚡ PURE SPEED BENCHMARK")
            report.append("-" * 30)
            sorted_speed = sorted(speed_results.items(), 
                                key=lambda x: x[1].predictions_per_second, 
                                reverse=True)
            
            for model_name, metrics in sorted_speed:
                pps = metrics.predictions_per_second
                ms = metrics.avg_time_per_prediction * 1000
                report.append(f"{model_name:20} {pps:8.0f} pred/sec ({ms:6.2f}ms)")
        
        # Recommendations
        report.append("\n💡 RECOMMENDATIONS")
        report.append("-" * 20)
        
        best_accuracy = max(results.values(), key=lambda x: x.accuracy)
        best_speed = max(results.values(), key=lambda x: x.speed_metrics.predictions_per_second)
        
        report.append(f"🎯 Best Accuracy: {best_accuracy.model_name} ({best_accuracy.accuracy:.1%})")
        report.append(f"⚡ Fastest Model: {best_speed.model_name} ({best_speed.speed_metrics.predictions_per_second:.0f} pred/sec)")
        
        # Find balanced model (good accuracy + speed)
        balanced_scores = {}
        for name, result in results.items():
            # Normalize scores (0-1) and combine
            max_acc = max(r.accuracy for r in results.values())
            max_speed = max(r.speed_metrics.predictions_per_second for r in results.values())
            
            norm_acc = result.accuracy / max_acc if max_acc > 0 else 0
            norm_speed = result.speed_metrics.predictions_per_second / max_speed if max_speed > 0 else 0
            
            balanced_scores[name] = (norm_acc + norm_speed) / 2
        
        best_balanced = max(balanced_scores.items(), key=lambda x: x[1])
        report.append(f"⚖️  Best Balanced: {best_balanced[0]} (score: {best_balanced[1]:.2f})")
        
        if best_accuracy.accuracy < 0.7:
            report.append("\n⚠️  All models show accuracy < 70%. Consider:")
            report.append("   • Expanding training data")
            report.append("   • Improving feature engineering")
            report.append("   • Adding domain-specific models")
        
        return "\n".join(report)
    
    def save_results(self, results: Dict[str, OptimizedResult], 
                    speed_results: Optional[Dict[str, SpeedMetrics]] = None,
                    filename: str = "speed_optimized_results.json"):
        """Save evaluation results to JSON file."""
        data = {
            "evaluation_results": {
                name: {
                    "accuracy": result.accuracy,
                    "fuzzy_accuracy": result.fuzzy_accuracy,
                    "confidence_avg": result.confidence_avg,
                    "total_predictions": result.total_predictions,
                    "error_rate": result.error_rate,
                    "speed_metrics": {
                        "total_time": result.speed_metrics.total_time,
                        "avg_time_per_prediction": result.speed_metrics.avg_time_per_prediction,
                        "predictions_per_second": result.speed_metrics.predictions_per_second,
                        "memory_usage_mb": result.speed_metrics.memory_usage_mb
                    }
                }
                for name, result in results.items()
            }
        }
        
        if speed_results:
            data["speed_benchmark"] = {
                name: {
                    "predictions_per_second": metrics.predictions_per_second,
                    "avg_time_per_prediction": metrics.avg_time_per_prediction,
                    "total_time": metrics.total_time
                }
                for name, metrics in speed_results.items()
            }
        
        os.makedirs("evaluation_results", exist_ok=True)
        filepath = os.path.join("evaluation_results", filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        
        print(f"💾 Results saved to: {filepath}")
        return filepath

# Main execution
if __name__ == "__main__":
    print("🚀 Speed-Optimized Model Evaluation")
    print("=" * 40)
    
    # Initialize evaluator
    evaluator = SpeedOptimizedEvaluator(use_multiprocessing=True, max_workers=4)
    
    # Generate test data
    print("\n📊 Generating test data...")
    generator = BenchmarkDataGenerator()
    test_data = generator.generate_comprehensive_dataset()
    
    # Convert to required format - handle both dict and tuple formats
    test_examples = []
    for example in test_data:
        if isinstance(example, dict):
            test_examples.append((example['text'], example['intent']))
        elif isinstance(example, (list, tuple)) and len(example) >= 2:
            test_examples.append((example[0], example[1]))
        else:
            print(f"⚠️  Skipping invalid example format: {example}")
    
    # If no valid examples, create some basic ones
    if not test_examples:
        print("⚠️  No valid test data found, creating basic examples...")
        from evaluation.benchmark_intents import ESTABLISHED_INTENTS
        for intent, intent_data in ESTABLISHED_INTENTS.items():
            examples = intent_data.get('examples', [])
            for text in examples[:5]:  # Take first 5 examples per intent
                test_examples.append((text, intent))
    
    print(f"✅ Test data ready: {len(test_examples)} examples")
    
    # Run evaluation
    print("\n🔄 Running comprehensive evaluation...")
    results = evaluator.evaluate_models_fast(test_examples, batch_size=25)
    
    # Run speed benchmark
    print("\n⚡ Running speed benchmark...")
    speed_results = evaluator.benchmark_speed(iterations=500)
    
    # Generate report
    report = evaluator.generate_performance_report(results, speed_results)
    print("\n" + report)
    
    # Save results
    evaluator.save_results(results, speed_results)
    
    print("\n✅ Speed-optimized evaluation complete!")