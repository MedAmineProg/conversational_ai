import os
import sys
import json
import time
import numpy as np
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.domain_datasets import DomainDatasetManager, DomainDataset
from evaluation.final_comprehensive_evaluation import FinalComprehensiveEvaluator, ComprehensiveMetrics
from evaluation.benchmark_intents import ESTABLISHED_INTENTS
from evaluation.intent_mapping import IntentMapper
from evaluation.improved_classifiers import (
    ImprovedRuleBasedClassifier,
    HybridNLUClassifier,
    LLMIntentClassifier,
    EnsembleClassifier
)
from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier

@dataclass
class DomainEvaluationMetrics:
    """Metrics for domain-specific evaluation."""
    dataset_name: str
    model_name: str
    
    # Standard metrics
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    
    # Domain-specific metrics
    cross_domain_accuracy: float  # Accuracy on domain-specific data
    intent_coverage: float  # Percentage of domain intents correctly mapped
    domain_adaptation_score: float  # How well model adapts to domain
    
    # Detailed breakdowns
    per_intent_metrics: Dict[str, Dict[str, float]]
    confusion_matrix: List[List[int]]
    
    # Performance metrics
    processing_time: float
    predictions_per_second: float
    
    # Metadata
    num_test_examples: int
    num_domain_intents: int
    evaluation_date: str

class DomainEvaluator:
    """
    Comprehensive evaluator for domain-specific datasets.
    Provides cross-domain evaluation, domain adaptation analysis, and comparative studies.
    """
    
    def __init__(self):
        self.domain_manager = DomainDatasetManager()
        self.base_evaluator = FinalComprehensiveEvaluator()
        self.intent_mapper = IntentMapper()
        self.models = self._initialize_models()
        
        print("🌐 Domain Evaluator Initialized")
        print(f"   🤖 Models: {len(self.models)}")
        print(f"   📊 Available datasets: {self.domain_manager.get_available_datasets()}")
    
    def _initialize_models(self) -> Dict[str, Any]:
        """Initialize all available models for domain evaluation."""
        models = {}
        
        print("🔄 Initializing models for domain evaluation...")
        
        try:
            models["Enhanced NLU"] = EnhancedIntentClassifier()
            print("   ✅ Enhanced NLU loaded")
        except Exception as e:
            print(f"   ❌ Enhanced NLU failed: {e}")
        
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
    
    def evaluate_on_domain_dataset(self, dataset_name: str, model_name: str = None) -> Dict[str, DomainEvaluationMetrics]:
        """
        Evaluate models on a specific domain dataset.
        
        Args:
            dataset_name: Name of domain dataset (e.g., 'banking77')
            model_name: Specific model to evaluate (None for all models)
            
        Returns:
            Dictionary of evaluation results per model
        """
        print(f"\n🌐 Evaluating on {dataset_name.upper()} dataset")
        print("=" * 50)
        
        # Load domain dataset
        try:
            domain_dataset = self.domain_manager.load_dataset(dataset_name)
        except Exception as e:
            print(f"❌ Failed to load {dataset_name}: {e}")
            return {}
        
        # Create train/test split
        train_data, test_data = self.domain_manager.create_cross_domain_evaluation_split(domain_dataset)
        
        # Select models to evaluate
        models_to_evaluate = {model_name: self.models[model_name]} if model_name and model_name in self.models else self.models
        
        results = {}
        
        for name, model in models_to_evaluate.items():
            print(f"\n🤖 Evaluating {name} on {dataset_name}...")
            
            try:
                metrics = self._evaluate_model_on_domain(model, name, test_data, domain_dataset)
                results[name] = metrics
                
                print(f"   ✅ {name}: {metrics.accuracy:.3f} accuracy, {metrics.cross_domain_accuracy:.3f} cross-domain")
                
            except Exception as e:
                print(f"   ❌ {name} failed: {e}")
                continue
        
        return results
    
    def _evaluate_model_on_domain(self, model, model_name: str, test_data: List[Tuple[str, str]], 
                                domain_dataset: DomainDataset) -> DomainEvaluationMetrics:
        """
        Evaluate a single model on domain data.
        
        Args:
            model: Model instance to evaluate
            model_name: Name of the model
            test_data: Test data as (text, intent) tuples
            domain_dataset: Domain dataset metadata
            
        Returns:
            DomainEvaluationMetrics with comprehensive results
        """
        start_time = time.time()
        
        # Prepare test data
        texts = [item[0] for item in test_data]
        true_intents = [item[1] for item in test_data]
        
        # Get predictions
        predictions = []
        confidences = []
        
        for text in texts:
            try:
                if hasattr(model, 'classify_intent'):
                    result = model.classify_intent(text)
                    if isinstance(result, dict):
                        pred_intent = result.get('intent', 'unknown')
                        confidence = result.get('confidence', 0.0)
                    else:
                        pred_intent = str(result)
                        confidence = 0.5
                elif hasattr(model, 'predict'):
                    pred_intent = model.predict(text)
                    confidence = 0.5
                else:
                    pred_intent = 'unknown'
                    confidence = 0.0
                
                predictions.append(pred_intent)
                confidences.append(confidence)
                
            except Exception as e:
                print(f"   ⚠️ Prediction failed for '{text[:50]}...': {e}")
                predictions.append('unknown')
                confidences.append(0.0)
        
        processing_time = time.time() - start_time
        
        # Map domain intents to general intents for cross-domain evaluation
        mapped_true_intents = []
        mapped_predictions = []
        
        for true_intent, pred_intent in zip(true_intents, predictions):
            mapped_true = self.intent_mapper.map_banking_intent(true_intent)
            mapped_pred = self.intent_mapper.map_banking_intent(pred_intent)
            
            mapped_true_intents.append(mapped_true)
            mapped_predictions.append(mapped_pred)
        
        # Calculate standard metrics using mapped intents (since models are trained on general intents)
        accuracy = accuracy_score(mapped_true_intents, mapped_predictions)
        cross_domain_accuracy = accuracy_score(true_intents, predictions)  # Original domain accuracy
        
        # Calculate precision, recall, F1 using mapped intents
        precision, recall, f1, _ = precision_recall_fscore_support(
            mapped_true_intents, mapped_predictions, average='weighted', zero_division=0
        )
        
        # Calculate per-intent metrics using mapped intents
        unique_intents = list(set(mapped_true_intents))
        per_intent_metrics = {}
        
        for intent in unique_intents:
            intent_true = [1 if t == intent else 0 for t in mapped_true_intents]
            intent_pred = [1 if p == intent else 0 for p in mapped_predictions]
            
            if sum(intent_true) > 0:  # Only calculate if intent exists in true labels
                intent_precision, intent_recall, intent_f1, _ = precision_recall_fscore_support(
                    intent_true, intent_pred, average='binary', zero_division=0
                )
                per_intent_metrics[intent] = {
                    'precision': float(intent_precision),
                    'recall': float(intent_recall),
                    'f1': float(intent_f1)
                }
        
        # Calculate confusion matrix using mapped intents
        cm = confusion_matrix(mapped_true_intents, mapped_predictions, labels=unique_intents)
        
        # Calculate domain adaptation score
        intent_coverage = len([intent for intent in unique_intents if intent in mapped_predictions]) / len(unique_intents)
        domain_adaptation_score = (accuracy + cross_domain_accuracy + intent_coverage) / 3
        
        # Calculate performance metrics
        predictions_per_second = len(test_data) / processing_time if processing_time > 0 else 0
        
        return DomainEvaluationMetrics(
            dataset_name=domain_dataset.name,
            model_name=model_name,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            cross_domain_accuracy=cross_domain_accuracy,
            intent_coverage=intent_coverage,
            domain_adaptation_score=domain_adaptation_score,
            per_intent_metrics=per_intent_metrics,
            confusion_matrix=cm.tolist(),
            processing_time=processing_time,
            predictions_per_second=predictions_per_second,
            num_test_examples=len(test_data),
            num_domain_intents=len(unique_intents),
            evaluation_date=datetime.now().isoformat()
        )
    
    def compare_domain_vs_general_performance(self, dataset_name: str) -> Dict[str, Any]:
        """
        Compare model performance on domain-specific vs general datasets.
        
        Args:
            dataset_name: Domain dataset to compare against
            
        Returns:
            Comprehensive comparison results
        """
        print(f"\n📊 Comparing Domain vs General Performance")
        print("=" * 50)
        
        # Evaluate on domain dataset
        domain_results = self.evaluate_on_domain_dataset(dataset_name)
        
        # Evaluate on general dataset (using base evaluator)
        print(f"\n🎯 Evaluating on general dataset...")
        general_results = self.base_evaluator.run_comprehensive_evaluation(examples_per_intent=15)
        
        # Create comparison
        comparison = {
            'domain_dataset': dataset_name,
            'evaluation_date': datetime.now().isoformat(),
            'domain_results': {},
            'general_results': {},
            'performance_comparison': {},
            'insights': []
        }
        
        # Convert domain results to dict
        for model_name, metrics in domain_results.items():
            comparison['domain_results'][model_name] = asdict(metrics)
        
        # Convert general results to dict
        for model_name, metrics in general_results.items():
            comparison['general_results'][model_name] = asdict(metrics)
        
        # Calculate performance differences
        for model_name in domain_results.keys():
            if model_name in general_results:
                domain_acc = domain_results[model_name].accuracy
                general_acc = general_results[model_name].accuracy
                
                comparison['performance_comparison'][model_name] = {
                    'domain_accuracy': domain_acc,
                    'general_accuracy': general_acc,
                    'accuracy_difference': domain_acc - general_acc,
                    'relative_performance': domain_acc / general_acc if general_acc > 0 else 0,
                    'domain_adaptation_score': domain_results[model_name].domain_adaptation_score
                }
        
        # Generate insights
        insights = self._generate_comparison_insights(comparison)
        comparison['insights'] = insights
        
        return comparison
    
    def _generate_comparison_insights(self, comparison: Dict[str, Any]) -> List[str]:
        """Generate insights from domain vs general comparison."""
        insights = []
        
        perf_comp = comparison['performance_comparison']
        
        if perf_comp:
            # Find best performing model on domain data
            best_domain_model = max(perf_comp.keys(), 
                                  key=lambda x: perf_comp[x]['domain_accuracy'])
            best_domain_acc = perf_comp[best_domain_model]['domain_accuracy']
            
            insights.append(f"🏆 Best domain performance: {best_domain_model} ({best_domain_acc:.3f} accuracy)")
            
            # Find model with best domain adaptation
            best_adaptation_model = max(perf_comp.keys(), 
                                      key=lambda x: perf_comp[x]['domain_adaptation_score'])
            best_adaptation_score = perf_comp[best_adaptation_model]['domain_adaptation_score']
            
            insights.append(f"🎯 Best domain adaptation: {best_adaptation_model} ({best_adaptation_score:.3f} score)")
            
            # Analyze performance drops
            significant_drops = []
            for model, metrics in perf_comp.items():
                if metrics['accuracy_difference'] < -0.1:  # 10% drop
                    significant_drops.append((model, metrics['accuracy_difference']))
            
            if significant_drops:
                insights.append(f"⚠️ Significant performance drops detected in {len(significant_drops)} models")
            
            # Analyze performance improvements
            improvements = []
            for model, metrics in perf_comp.items():
                if metrics['accuracy_difference'] > 0.05:  # 5% improvement
                    improvements.append((model, metrics['accuracy_difference']))
            
            if improvements:
                insights.append(f"📈 Performance improvements in {len(improvements)} models on domain data")
        
        return insights
    
    def save_domain_evaluation_results(self, results: Dict[str, Any], 
                                     filename: str = None) -> str:
        """
        Save domain evaluation results to JSON file.
        
        Args:
            results: Evaluation results to save
            filename: Output filename (auto-generated if None)
            
        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"domain_evaluation_{timestamp}.json"
        
        # Ensure results directory exists
        results_dir = "evaluation_results"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
        
        filepath = os.path.join(results_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"💾 Results saved to: {filepath}")
        return filepath
    
    def generate_domain_evaluation_report(self, results: Dict[str, Any]) -> str:
        """
        Generate a comprehensive report from domain evaluation results.
        
        Args:
            results: Domain evaluation results
            
        Returns:
            Formatted report string
        """
        report = []
        report.append("🌐 DOMAIN EVALUATION REPORT")
        report.append("=" * 50)
        
        if 'domain_dataset' in results:
            report.append(f"📊 Dataset: {results['domain_dataset'].upper()}")
        
        if 'evaluation_date' in results:
            report.append(f"📅 Date: {results['evaluation_date']}")
        
        report.append("")
        
        # Domain results summary
        if 'domain_results' in results:
            report.append("🎯 DOMAIN PERFORMANCE SUMMARY")
            report.append("-" * 30)
            
            for model_name, metrics in results['domain_results'].items():
                acc = metrics['accuracy']
                cross_acc = metrics['cross_domain_accuracy']
                adapt_score = metrics['domain_adaptation_score']
                
                report.append(f"{model_name:20} | Acc: {acc:.3f} | Cross: {cross_acc:.3f} | Adapt: {adapt_score:.3f}")
            
            report.append("")
        
        # Performance comparison
        if 'performance_comparison' in results:
            report.append("📈 DOMAIN vs GENERAL COMPARISON")
            report.append("-" * 35)
            
            for model_name, comp in results['performance_comparison'].items():
                domain_acc = comp['domain_accuracy']
                general_acc = comp['general_accuracy']
                diff = comp['accuracy_difference']
                
                status = "📈" if diff > 0 else "📉" if diff < -0.05 else "➡️"
                report.append(f"{status} {model_name:20} | Domain: {domain_acc:.3f} | General: {general_acc:.3f} | Diff: {diff:+.3f}")
            
            report.append("")
        
        # Insights
        if 'insights' in results:
            report.append("💡 KEY INSIGHTS")
            report.append("-" * 15)
            
            for insight in results['insights']:
                report.append(f"• {insight}")
            
            report.append("")
        
        # Recommendations
        report.append("🎯 RECOMMENDATIONS")
        report.append("-" * 20)
        report.append("• Use domain-specific training data to improve performance")
        report.append("• Consider ensemble methods for better domain adaptation")
        report.append("• Implement domain-aware intent mapping strategies")
        report.append("• Evaluate on additional domain datasets for robustness")
        
        return "\n".join(report)

if __name__ == "__main__":
    print("🌐 Domain Evaluation System")
    print("=" * 30)
    
    evaluator = DomainEvaluator()
    
    # Run domain evaluation on BANKING77
    print("\n🏦 Running BANKING77 evaluation...")
    banking_results = evaluator.evaluate_on_domain_dataset("banking77")
    
    if banking_results:
        # Save results
        evaluator.save_domain_evaluation_results(
            {'banking77_results': {k: asdict(v) for k, v in banking_results.items()}},
            "banking77_evaluation.json"
        )
        
        # Run comparison
        print("\n📊 Running domain vs general comparison...")
        comparison = evaluator.compare_domain_vs_general_performance("banking77")
        
        # Generate and display report
        report = evaluator.generate_domain_evaluation_report(comparison)
        print("\n" + report)
        
        # Save comparison results
        evaluator.save_domain_evaluation_results(comparison, "domain_vs_general_comparison.json")
        
        print("\n✅ Domain evaluation complete!")
    else:
        print("❌ No results generated - check model initialization")