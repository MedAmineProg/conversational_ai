import os
import sys
import json
import time
from typing import Dict, List, Any, Tuple
import numpy as np
from collections import defaultdict

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.phase1_improvements import Phase1ImprovedClassifier, Phase1EnsembleClassifier
from evaluation.improved_classifiers import (
    ImprovedRuleBasedClassifier, 
    HybridNLUClassifier, 
    LLMIntentClassifier, 
    EnsembleClassifier
)
from evaluation.domain_datasets import DomainDatasetManager
from evaluation.intent_mapper import IntentMapper
from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier

class Phase1ComprehensiveEvaluator:
    """
    Comprehensive evaluation comparing Phase 1 improvements 
    against original models on real-world datasets.
    """
    
    def __init__(self, rate_limit_delay: float = 1.0):
        self.rate_limit_delay = rate_limit_delay
        self.intent_mapper = IntentMapper()
        self.dataset_manager = DomainDatasetManager()
        
        # Initialize all classifiers
        print("🔄 Initializing classifiers...")
        self.classifiers = {
            # Original models
            "Enhanced NLU (Original)": EnhancedIntentClassifier(),
            "Improved Rule-Based": ImprovedRuleBasedClassifier(),
            "Hybrid NLU": HybridNLUClassifier(),
            "LLM Simulated": LLMIntentClassifier(rate_limit_delay=rate_limit_delay),
            "Ensemble (Original)": EnsembleClassifier(llm_rate_limit_delay=rate_limit_delay),
            
            # Phase 1 improvements
            "Phase1 Improved": Phase1ImprovedClassifier(),
            "Phase1 Ensemble": Phase1EnsembleClassifier(rate_limit_delay=rate_limit_delay)
        }
        print("✅ All classifiers initialized")
    
    def evaluate_on_dataset(self, dataset_name: str = "banking77", max_examples: int = 50) -> Dict[str, Any]:
        """
        Evaluate all classifiers on a specific dataset.
        
        Args:
            dataset_name: Name of dataset to evaluate on
            max_examples: Maximum number of examples to test
            
        Returns:
            Comprehensive evaluation results
        """
        print(f"\n🎯 Starting comprehensive evaluation on {dataset_name.upper()}")
        print(f"📊 Testing with {max_examples} examples")
        print("=" * 60)
        
        # Load dataset
        if dataset_name.lower() == "banking77":
            dataset = self.dataset_manager.load_banking77()
        else:
            raise ValueError(f"Dataset {dataset_name} not supported")
        
        # Sample examples for evaluation
        test_examples = dataset.data[:max_examples]
        
        results = {
            "dataset": dataset_name,
            "total_examples": len(test_examples),
            "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "classifier_results": {},
            "performance_comparison": {},
            "improvements_analysis": {}
        }
        
        # Evaluate each classifier
        for classifier_name, classifier in self.classifiers.items():
            print(f"\n🔍 Evaluating {classifier_name}...")
            
            classifier_results = {
                "predictions": [],
                "correct_predictions": 0,
                "total_predictions": 0,
                "accuracy": 0.0,
                "average_confidence": 0.0,
                "processing_time": 0.0,
                "intent_performance": defaultdict(lambda: {"correct": 0, "total": 0, "accuracy": 0.0})
            }
            
            start_time = time.time()
            confidences = []
            
            for i, (text, true_intent) in enumerate(test_examples):
                try:
                    # Get prediction based on classifier type
                    if hasattr(classifier, 'classify_intent'):
                        result = classifier.classify_intent(text)
                        predicted_intent = result['intent']
                        confidence = result.get('confidence', 0.0)
                    elif hasattr(classifier, 'classify_intent_and_extract_entities'):
                        # For EnhancedIntentClassifier
                        predicted_intent, entities, confidence = classifier.classify_intent_and_extract_entities(text)
                    else:
                        print(f"⚠️ Unknown classifier interface for {classifier_name}")
                        continue
                    
                    # Map intents for comparison
                    mapped_predicted = self.intent_mapper.map_to_benchmark(predicted_intent)
                    mapped_true = self.intent_mapper.map_to_benchmark(true_intent)
                    
                    # Check if prediction is correct
                    is_correct = (mapped_predicted == mapped_true) or \
                                self.intent_mapper.fuzzy_match_intent(predicted_intent, true_intent)
                    
                    # Store prediction
                    prediction_data = {
                        "text": text,
                        "true_intent": true_intent,
                        "predicted_intent": predicted_intent,
                        "mapped_true": mapped_true,
                        "mapped_predicted": mapped_predicted,
                        "confidence": confidence,
                        "is_correct": is_correct
                    }
                    
                    classifier_results["predictions"].append(prediction_data)
                    
                    # Update counters
                    if is_correct:
                        classifier_results["correct_predictions"] += 1
                    classifier_results["total_predictions"] += 1
                    confidences.append(confidence)
                    
                    # Update per-intent performance
                    intent_perf = classifier_results["intent_performance"][mapped_true]
                    intent_perf["total"] += 1
                    if is_correct:
                        intent_perf["correct"] += 1
                    
                    # Rate limiting
                    if self.rate_limit_delay > 0:
                        time.sleep(self.rate_limit_delay)
                    
                    # Progress indicator
                    if (i + 1) % 10 == 0:
                        current_accuracy = classifier_results["correct_predictions"] / classifier_results["total_predictions"]
                        print(f"  Progress: {i+1}/{len(test_examples)} - Current accuracy: {current_accuracy:.1%}")
                        
                except Exception as e:
                    print(f"  ⚠️ Error processing example {i+1}: {e}")
                    continue
            
            # Calculate final metrics
            processing_time = time.time() - start_time
            classifier_results["processing_time"] = processing_time
            
            if classifier_results["total_predictions"] > 0:
                classifier_results["accuracy"] = classifier_results["correct_predictions"] / classifier_results["total_predictions"]
                classifier_results["average_confidence"] = np.mean(confidences) if confidences else 0.0
                
                # Calculate per-intent accuracies
                for intent, perf in classifier_results["intent_performance"].items():
                    if perf["total"] > 0:
                        perf["accuracy"] = perf["correct"] / perf["total"]
            
            results["classifier_results"][classifier_name] = classifier_results
            
            print(f"  ✅ {classifier_name}: {classifier_results['accuracy']:.1%} accuracy, {classifier_results['average_confidence']:.1%} avg confidence")
            print(f"     Processing time: {processing_time:.1f}s ({processing_time/len(test_examples):.2f}s per example)")
        
        # Performance comparison analysis
        results["performance_comparison"] = self._analyze_performance_comparison(results["classifier_results"])
        
        # Improvements analysis
        results["improvements_analysis"] = self._analyze_improvements(results["classifier_results"])
        
        return results
    
    def _analyze_performance_comparison(self, classifier_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze performance differences between classifiers.
        """
        comparison = {
            "accuracy_ranking": [],
            "confidence_ranking": [],
            "speed_ranking": [],
            "phase1_improvements": {}
        }
        
        # Sort by accuracy
        accuracy_sorted = sorted(
            classifier_results.items(),
            key=lambda x: x[1]['accuracy'],
            reverse=True
        )
        comparison["accuracy_ranking"] = [
            {"name": name, "accuracy": results['accuracy'], "confidence": results['average_confidence']}
            for name, results in accuracy_sorted
        ]
        
        # Sort by confidence
        confidence_sorted = sorted(
            classifier_results.items(),
            key=lambda x: x[1]['average_confidence'],
            reverse=True
        )
        comparison["confidence_ranking"] = [
            {"name": name, "confidence": results['average_confidence'], "accuracy": results['accuracy']}
            for name, results in confidence_sorted
        ]
        
        # Sort by speed (lower is better)
        speed_sorted = sorted(
            classifier_results.items(),
            key=lambda x: x[1]['processing_time']
        )
        comparison["speed_ranking"] = [
            {"name": name, "time": results['processing_time'], "time_per_example": results['processing_time']/max(results['total_predictions'], 1)}
            for name, results in speed_sorted
        ]
        
        # Analyze Phase 1 improvements
        phase1_classifiers = [name for name in classifier_results.keys() if "Phase1" in name]
        original_classifiers = [name for name in classifier_results.keys() if "Phase1" not in name]
        
        if phase1_classifiers and original_classifiers:
            best_phase1 = max(phase1_classifiers, key=lambda x: classifier_results[x]['accuracy'])
            best_original = max(original_classifiers, key=lambda x: classifier_results[x]['accuracy'])
            
            comparison["phase1_improvements"] = {
                "best_phase1": {
                    "name": best_phase1,
                    "accuracy": classifier_results[best_phase1]['accuracy'],
                    "confidence": classifier_results[best_phase1]['average_confidence']
                },
                "best_original": {
                    "name": best_original,
                    "accuracy": classifier_results[best_original]['accuracy'],
                    "confidence": classifier_results[best_original]['average_confidence']
                },
                "accuracy_improvement": classifier_results[best_phase1]['accuracy'] - classifier_results[best_original]['accuracy'],
                "confidence_improvement": classifier_results[best_phase1]['average_confidence'] - classifier_results[best_original]['average_confidence']
            }
        
        return comparison
    
    def _analyze_improvements(self, classifier_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze specific improvements from Phase 1.
        """
        improvements = {
            "key_improvements": [],
            "performance_gains": {},
            "recommendations": []
        }
        
        # Identify key improvements
        phase1_results = {name: results for name, results in classifier_results.items() if "Phase1" in name}
        original_results = {name: results for name, results in classifier_results.items() if "Phase1" not in name}
        
        if phase1_results and original_results:
            avg_phase1_accuracy = np.mean([r['accuracy'] for r in phase1_results.values()])
            avg_original_accuracy = np.mean([r['accuracy'] for r in original_results.values()])
            
            avg_phase1_confidence = np.mean([r['average_confidence'] for r in phase1_results.values()])
            avg_original_confidence = np.mean([r['average_confidence'] for r in original_results.values()])
            
            improvements["key_improvements"] = [
                "Enhanced multi-stage classification pipeline",
                "Context-aware pattern matching",
                "Domain-specific training data integration",
                "Intelligent ensemble weighting",
                "Entity-based scoring enhancement"
            ]
            
            improvements["performance_gains"] = {
                "average_accuracy_gain": avg_phase1_accuracy - avg_original_accuracy,
                "average_confidence_gain": avg_phase1_confidence - avg_original_confidence,
                "relative_accuracy_improvement": (avg_phase1_accuracy - avg_original_accuracy) / avg_original_accuracy if avg_original_accuracy > 0 else 0,
                "relative_confidence_improvement": (avg_phase1_confidence - avg_original_confidence) / avg_original_confidence if avg_original_confidence > 0 else 0
            }
            
            # Generate recommendations
            if improvements["performance_gains"]["average_accuracy_gain"] > 0.05:
                improvements["recommendations"].append("✅ Phase 1 improvements show significant accuracy gains - recommend deployment")
            
            if improvements["performance_gains"]["average_confidence_gain"] > 0.1:
                improvements["recommendations"].append("✅ Phase 1 improvements show strong confidence improvements")
            
            improvements["recommendations"].extend([
                "🔄 Continue with Phase 2: Advanced model architectures",
                "📊 Implement A/B testing for production validation",
                "🎯 Focus on domain-specific fine-tuning for target industries",
                "⚡ Optimize processing speed for high-volume scenarios"
            ])
        
        return improvements
    
    def save_results(self, results: Dict[str, Any], filename: str = None) -> str:
        """
        Save evaluation results to file.
        """
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"evaluation_results/phase1_comprehensive_evaluation_{timestamp}.json"
        
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        
        return filename
    
    def print_summary(self, results: Dict[str, Any]):
        """
        Print a comprehensive summary of evaluation results.
        """
        print("\n" + "=" * 80)
        print("🎯 PHASE 1 COMPREHENSIVE EVALUATION SUMMARY")
        print("=" * 80)
        
        print(f"\n📊 Dataset: {results['dataset'].upper()}")
        print(f"📈 Examples tested: {results['total_examples']}")
        print(f"⏰ Evaluation completed: {results['evaluation_timestamp']}")
        
        # Accuracy ranking
        print("\n🏆 ACCURACY RANKING")
        print("-" * 40)
        for i, classifier in enumerate(results['performance_comparison']['accuracy_ranking'], 1):
            name = classifier['name']
            accuracy = classifier['accuracy']
            confidence = classifier['confidence']
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            phase_indicator = "🚀" if "Phase1" in name else "📊"
            print(f"{medal} {phase_indicator} {name:25} → {accuracy:.1%} accuracy, {confidence:.1%} confidence")
        
        # Phase 1 improvements
        if 'phase1_improvements' in results['performance_comparison'] and results['performance_comparison']['phase1_improvements']:
            improvements = results['performance_comparison']['phase1_improvements']
            print("\n🚀 PHASE 1 IMPROVEMENTS")
            print("-" * 30)
            print(f"Best Phase1: {improvements['best_phase1']['name']} ({improvements['best_phase1']['accuracy']:.1%})")
            print(f"Best Original: {improvements['best_original']['name']} ({improvements['best_original']['accuracy']:.1%})")
            print(f"Accuracy Gain: {improvements['accuracy_improvement']:+.1%}")
            print(f"Confidence Gain: {improvements['confidence_improvement']:+.1%}")
        
        # Performance gains
        if 'performance_gains' in results['improvements_analysis']:
            gains = results['improvements_analysis']['performance_gains']
            print("\n📈 PERFORMANCE GAINS")
            print("-" * 25)
            print(f"Average accuracy improvement: {gains['average_accuracy_gain']:+.1%}")
            print(f"Average confidence improvement: {gains['average_confidence_gain']:+.1%}")
            print(f"Relative accuracy improvement: {gains['relative_accuracy_improvement']:+.1%}")
            print(f"Relative confidence improvement: {gains['relative_confidence_improvement']:+.1%}")
        
        # Key improvements
        if 'key_improvements' in results['improvements_analysis']:
            print("\n✨ KEY IMPROVEMENTS")
            print("-" * 20)
            for improvement in results['improvements_analysis']['key_improvements']:
                print(f"✅ {improvement}")
        
        # Recommendations
        if 'recommendations' in results['improvements_analysis']:
            print("\n🎯 RECOMMENDATIONS")
            print("-" * 20)
            for recommendation in results['improvements_analysis']['recommendations']:
                print(f"{recommendation}")
        
        print("\n" + "=" * 80)

def main():
    """
    Run comprehensive Phase 1 evaluation.
    """
    print("🚀 Starting Phase 1 Comprehensive Evaluation")
    print("=" * 50)
    
    # Initialize evaluator
    evaluator = Phase1ComprehensiveEvaluator(rate_limit_delay=0.5)  # Faster for demo
    
    # Run evaluation
    results = evaluator.evaluate_on_dataset(
        dataset_name="banking77",
        max_examples=30  # Reasonable size for demonstration
    )
    
    # Save results
    filename = evaluator.save_results(results)
    print(f"\n💾 Results saved to: {filename}")
    
    # Print summary
    evaluator.print_summary(results)
    
    return results

if __name__ == "__main__":
    results = main()