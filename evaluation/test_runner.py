import asyncio
import json
import time
from typing import Dict, List, Any, Optional
from datetime import datetime
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.model_evaluator import ModelEvaluator
from evaluation.benchmark_intents import BenchmarkDataGenerator, ESTABLISHED_INTENTS
from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier

class ModelTestRunner:
    """
    Comprehensive test runner for comparing NLU models against established benchmarks.
    """
    
    def __init__(self):
        self.evaluator = ModelEvaluator()
        self.benchmark_generator = BenchmarkDataGenerator()
        self.results_history = []
        
    async def run_comprehensive_evaluation(self, 
                                         models_to_test: List[str] = None,
                                         save_results: bool = True) -> Dict[str, Any]:
        """
        Run comprehensive evaluation across all models and benchmark datasets.
        
        Args:
            models_to_test: List of model names to test (None for all available)
            save_results: Whether to save results to file
        
        Returns:
            Comprehensive evaluation results
        """
        print("🚀 Starting Comprehensive Model Evaluation")
        print("=" * 50)
        
        # Generate benchmark datasets
        benchmark_data = self.benchmark_generator.generate_comprehensive_dataset()
        
        # Available models (will be expanded as we add LLM models)
        available_models = ['enhanced_nlu']  # Start with current model
        if models_to_test is None:
            models_to_test = available_models
        
        evaluation_results = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'models_tested': models_to_test,
                'total_test_cases': len(benchmark_data['standard_cases']) + len(benchmark_data['edge_cases']),
                'established_intents': list(ESTABLISHED_INTENTS.keys())
            },
            'model_results': {},
            'comparative_analysis': {},
            'benchmark_datasets': benchmark_data
        }
        
        # Test each model
        for model_name in models_to_test:
            print(f"\n📊 Testing Model: {model_name}")
            print("-" * 30)
            
            model_results = await self._test_single_model(
                model_name, 
                benchmark_data
            )
            
            evaluation_results['model_results'][model_name] = model_results
            
            # Print summary for this model
            self._print_model_summary(model_name, model_results)
        
        # Generate comparative analysis
        if len(models_to_test) > 1:
            evaluation_results['comparative_analysis'] = self._generate_comparative_analysis(
                evaluation_results['model_results']
            )
        
        # Save results
        if save_results:
            self._save_evaluation_results(evaluation_results)
        
        # Print final summary
        self._print_final_summary(evaluation_results)
        
        return evaluation_results
    
    async def _test_single_model(self, model_name: str, benchmark_data: Dict) -> Dict[str, Any]:
        """
        Test a single model against all benchmark datasets.
        
        Args:
            model_name: Name of the model to test
            benchmark_data: Benchmark datasets
        
        Returns:
            Results for this model
        """
        # Initialize model
        model = await self._initialize_model(model_name)
        
        results = {
            'model_name': model_name,
            'standard_cases': {},
            'edge_cases': {},
            'performance_metrics': {},
            'intent_breakdown': {},
            'error_analysis': []
        }
        
        # Test standard cases
        print("  Testing standard cases...")
        standard_results = await self._test_dataset(
            model, 
            benchmark_data['standard_cases'],
            "standard"
        )
        results['standard_cases'] = standard_results
        
        # Test edge cases
        print("  Testing edge cases...")
        edge_results = await self._test_dataset(
            model, 
            benchmark_data['edge_cases'],
            "edge"
        )
        results['edge_cases'] = edge_results
        
        # Calculate overall performance metrics
        results['performance_metrics'] = self._calculate_performance_metrics(
            standard_results, edge_results
        )
        
        # Generate intent breakdown
        results['intent_breakdown'] = self._generate_intent_breakdown(
            standard_results, edge_results
        )
        
        return results
    
    async def _initialize_model(self, model_name: str):
        """
        Initialize the specified model.
        
        Args:
            model_name: Name of the model to initialize
        
        Returns:
            Initialized model instance
        """
        if model_name == 'enhanced_nlu':
            nlu = EnhancedIntentClassifier()
            return nlu
        # Add more models here as they're implemented
        # elif model_name == 'llm_classifier':
        #     return LLMIntentClassifier()
        # elif model_name == 'hybrid_classifier':
        #     return HybridIntentClassifier()
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    async def _test_dataset(self, model, test_cases: List[Dict], dataset_type: str) -> Dict[str, Any]:
        """
        Test a model against a specific dataset.
        
        Args:
            model: The model to test
            test_cases: List of test cases
            dataset_type: Type of dataset ("standard" or "edge")
        
        Returns:
            Test results for this dataset
        """
        results = {
            'total_cases': len(test_cases),
            'correct_predictions': 0,
            'total_time': 0,
            'individual_results': [],
            'accuracy': 0.0,
            'avg_response_time': 0.0,
            'confidence_stats': {
                'avg_confidence': 0.0,
                'min_confidence': 1.0,
                'max_confidence': 0.0
            }
        }
        
        confidences = []
        
        for i, test_case in enumerate(test_cases):
            start_time = time.time()
            
            try:
                # Get prediction from model
                if hasattr(model, 'classify_intent_and_extract_entities'):
                    result = model.classify_intent_and_extract_entities(test_case['text'])
                    # Convert tuple result to dict format
                    if isinstance(result, tuple) and len(result) >= 3:
                        intent, entities, confidence = result
                        prediction = {'intent': intent, 'entities': entities, 'confidence': confidence}
                    else:
                        prediction = {'intent': 'unknown', 'entities': {}, 'confidence': 0.0}
                elif hasattr(model, 'classify_intent'):
                    prediction = await model.classify_intent(test_case['text'])
                else:
                    # Fallback for different model interfaces
                    prediction = await model.predict(test_case['text'])
                
                end_time = time.time()
                response_time = end_time - start_time
                
                # Extract intent and confidence
                if isinstance(prediction, dict):
                    predicted_intent = prediction.get('intent', 'unknown')
                    confidence = prediction.get('confidence', 0.0)
                else:
                    predicted_intent = str(prediction)
                    confidence = 0.5  # Default confidence if not provided
                
                # Check if prediction is correct
                is_correct = predicted_intent == test_case['expected_intent']
                if is_correct:
                    results['correct_predictions'] += 1
                
                # Track confidence
                confidences.append(confidence)
                
                # Store individual result
                individual_result = {
                    'test_case_id': i,
                    'input_text': test_case['text'],
                    'expected_intent': test_case['expected_intent'],
                    'predicted_intent': predicted_intent,
                    'confidence': confidence,
                    'is_correct': is_correct,
                    'response_time': response_time,
                    'priority': test_case.get('priority', 'medium')
                }
                
                results['individual_results'].append(individual_result)
                results['total_time'] += response_time
                
            except Exception as e:
                print(f"    Error testing case {i}: {str(e)}")
                # Record error
                error_result = {
                    'test_case_id': i,
                    'input_text': test_case['text'],
                    'expected_intent': test_case['expected_intent'],
                    'error': str(e),
                    'is_correct': False,
                    'response_time': 0.0
                }
                results['individual_results'].append(error_result)
        
        # Calculate final metrics
        if results['total_cases'] > 0:
            results['accuracy'] = results['correct_predictions'] / results['total_cases']
            results['avg_response_time'] = results['total_time'] / results['total_cases']
        
        if confidences:
            results['confidence_stats'] = {
                'avg_confidence': sum(confidences) / len(confidences),
                'min_confidence': min(confidences),
                'max_confidence': max(confidences)
            }
        
        return results
    
    def _calculate_performance_metrics(self, standard_results: Dict, edge_results: Dict) -> Dict[str, Any]:
        """
        Calculate overall performance metrics across all test cases.
        
        Args:
            standard_results: Results from standard test cases
            edge_results: Results from edge test cases
        
        Returns:
            Overall performance metrics
        """
        total_cases = standard_results['total_cases'] + edge_results['total_cases']
        total_correct = standard_results['correct_predictions'] + edge_results['correct_predictions']
        total_time = standard_results['total_time'] + edge_results['total_time']
        
        return {
            'overall_accuracy': total_correct / total_cases if total_cases > 0 else 0.0,
            'standard_accuracy': standard_results['accuracy'],
            'edge_case_accuracy': edge_results['accuracy'],
            'avg_response_time': total_time / total_cases if total_cases > 0 else 0.0,
            'total_test_cases': total_cases,
            'robustness_score': edge_results['accuracy'] / standard_results['accuracy'] if standard_results['accuracy'] > 0 else 0.0
        }
    
    def _generate_intent_breakdown(self, standard_results: Dict, edge_results: Dict) -> Dict[str, Any]:
        """
        Generate per-intent performance breakdown.
        
        Args:
            standard_results: Results from standard test cases
            edge_results: Results from edge test cases
        
        Returns:
            Per-intent performance breakdown
        """
        intent_stats = {}
        
        # Combine all results
        all_results = standard_results['individual_results'] + edge_results['individual_results']
        
        for result in all_results:
            intent = result['expected_intent']
            
            if intent not in intent_stats:
                intent_stats[intent] = {
                    'total_cases': 0,
                    'correct_predictions': 0,
                    'accuracy': 0.0,
                    'avg_confidence': 0.0,
                    'avg_response_time': 0.0,
                    'confidences': [],
                    'response_times': []
                }
            
            intent_stats[intent]['total_cases'] += 1
            if result['is_correct']:
                intent_stats[intent]['correct_predictions'] += 1
            
            if 'confidence' in result:
                intent_stats[intent]['confidences'].append(result['confidence'])
            if 'response_time' in result:
                intent_stats[intent]['response_times'].append(result['response_time'])
        
        # Calculate final stats for each intent
        for intent, stats in intent_stats.items():
            if stats['total_cases'] > 0:
                stats['accuracy'] = stats['correct_predictions'] / stats['total_cases']
            
            if stats['confidences']:
                stats['avg_confidence'] = sum(stats['confidences']) / len(stats['confidences'])
            
            if stats['response_times']:
                stats['avg_response_time'] = sum(stats['response_times']) / len(stats['response_times'])
            
            # Clean up temporary lists
            del stats['confidences']
            del stats['response_times']
        
        return intent_stats
    
    def _generate_comparative_analysis(self, model_results: Dict) -> Dict[str, Any]:
        """
        Generate comparative analysis between models.
        
        Args:
            model_results: Results from all tested models
        
        Returns:
            Comparative analysis
        """
        comparison = {
            'accuracy_ranking': [],
            'speed_ranking': [],
            'robustness_ranking': [],
            'best_per_intent': {},
            'overall_winner': None
        }
        
        # Rank models by different metrics
        models_by_accuracy = sorted(
            model_results.items(),
            key=lambda x: x[1]['performance_metrics']['overall_accuracy'],
            reverse=True
        )
        comparison['accuracy_ranking'] = [(name, data['performance_metrics']['overall_accuracy']) for name, data in models_by_accuracy]
        
        models_by_speed = sorted(
            model_results.items(),
            key=lambda x: x[1]['performance_metrics']['avg_response_time']
        )
        comparison['speed_ranking'] = [(name, data['performance_metrics']['avg_response_time']) for name, data in models_by_speed]
        
        models_by_robustness = sorted(
            model_results.items(),
            key=lambda x: x[1]['performance_metrics']['robustness_score'],
            reverse=True
        )
        comparison['robustness_ranking'] = [(name, data['performance_metrics']['robustness_score']) for name, data in models_by_robustness]
        
        # Determine overall winner (weighted score)
        if models_by_accuracy:
            comparison['overall_winner'] = models_by_accuracy[0][0]
        
        return comparison
    
    def _print_model_summary(self, model_name: str, results: Dict):
        """
        Print summary for a single model.
        
        Args:
            model_name: Name of the model
            results: Results for this model
        """
        metrics = results['performance_metrics']
        print(f"\n  📈 {model_name} Results:")
        print(f"    Overall Accuracy: {metrics['overall_accuracy']:.2%}")
        print(f"    Standard Cases: {metrics['standard_accuracy']:.2%}")
        print(f"    Edge Cases: {metrics['edge_case_accuracy']:.2%}")
        print(f"    Avg Response Time: {metrics['avg_response_time']:.3f}s")
        print(f"    Robustness Score: {metrics['robustness_score']:.2f}")
        
        # Show top performing intents
        intent_breakdown = results['intent_breakdown']
        top_intents = sorted(
            intent_breakdown.items(),
            key=lambda x: x[1]['accuracy'],
            reverse=True
        )[:3]
        
        print(f"    Top Performing Intents:")
        for intent, stats in top_intents:
            print(f"      - {intent}: {stats['accuracy']:.2%} ({stats['total_cases']} cases)")
    
    def _print_final_summary(self, evaluation_results: Dict):
        """
        Print final evaluation summary.
        
        Args:
            evaluation_results: Complete evaluation results
        """
        print("\n" + "=" * 50)
        print("🏆 FINAL EVALUATION SUMMARY")
        print("=" * 50)
        
        metadata = evaluation_results['metadata']
        print(f"📊 Total Test Cases: {metadata['total_test_cases']}")
        print(f"🎯 Intents Tested: {len(metadata['established_intents'])}")
        print(f"🤖 Models Tested: {len(metadata['models_tested'])}")
        
        if 'comparative_analysis' in evaluation_results:
            comparison = evaluation_results['comparative_analysis']
            
            print("\n🥇 Rankings:")
            print("  Accuracy:")
            for i, (model, accuracy) in enumerate(comparison['accuracy_ranking'], 1):
                print(f"    {i}. {model}: {accuracy:.2%}")
            
            print("  Speed:")
            for i, (model, speed) in enumerate(comparison['speed_ranking'], 1):
                print(f"    {i}. {model}: {speed:.3f}s")
            
            if comparison['overall_winner']:
                print(f"\n🏆 Overall Winner: {comparison['overall_winner']}")
        
        print(f"\n💾 Results saved with timestamp: {metadata['timestamp']}")
    
    def _save_evaluation_results(self, results: Dict):
        """
        Save evaluation results to JSON file.
        
        Args:
            results: Evaluation results to save
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"evaluation_results_{timestamp}.json"
        filepath = os.path.join("evaluation", filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Results saved to: {filepath}")

# Quick test function
async def quick_test():
    """
    Run a quick test of the current enhanced NLU model.
    """
    runner = ModelTestRunner()
    
    print("🚀 Running Quick Test of Enhanced NLU")
    print("=" * 40)
    
    # Test with a small subset
    test_cases = [
        {"text": "Hello", "expected_intent": "greeting"},
        {"text": "I want to book an appointment", "expected_intent": "appointment_booking"},
        {"text": "Can I speak to someone?", "expected_intent": "agent_availability"},
        {"text": "This is an emergency", "expected_intent": "emergency"},
        {"text": "Thank you, goodbye", "expected_intent": "goodbye"}
    ]
    
    # Initialize model
    nlu = EnhancedIntentClassifier()
    
    print("\n📊 Testing sample cases...")
    correct = 0
    total = len(test_cases)
    
    for i, case in enumerate(test_cases, 1):
        try:
            result = nlu.classify_intent_and_extract_entities(case['text'])
            # Convert to expected format
            if isinstance(result, tuple) and len(result) >= 3:
                intent, entities, confidence = result
                result = {'intent': intent, 'entities': entities, 'confidence': confidence}
            predicted = result.get('intent', 'unknown')
            expected = case['expected_intent']
            is_correct = predicted == expected
            
            if is_correct:
                correct += 1
                status = "✅"
            else:
                status = "❌"
            
            print(f"  {i}. {status} '{case['text']}' -> {predicted} (expected: {expected})")
            
        except Exception as e:
            print(f"  {i}. ❌ Error: {str(e)}")
    
    accuracy = correct / total
    print(f"\n📈 Quick Test Results: {correct}/{total} ({accuracy:.1%} accuracy)")
    
    if accuracy >= 0.8:
        print("🎉 Model performing well! Ready for comprehensive evaluation.")
    else:
        print("⚠️  Model needs improvement before comprehensive evaluation.")

# Main execution
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run NLU model evaluation')
    parser.add_argument('--quick', action='store_true', help='Run quick test only')
    parser.add_argument('--models', nargs='+', help='Specific models to test')
    
    args = parser.parse_args()
    
    if args.quick:
        asyncio.run(quick_test())
    else:
        runner = ModelTestRunner()
        asyncio.run(runner.run_comprehensive_evaluation(models_to_test=args.models))