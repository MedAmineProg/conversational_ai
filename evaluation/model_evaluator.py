import time
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from datetime import datetime
import psutil
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from .intent_mapper import IntentMapper

class ModelEvaluator:
    """
    Comprehensive model evaluation framework for comparing NLU models.
    Tracks performance metrics including accuracy, speed, memory usage, and confidence scores.
    """
    
    def __init__(self, output_dir: str = "evaluation_results"):
        self.models = {}
        self.results = []
        self.output_dir = output_dir
        self.benchmark_data = []
        self.intent_mapper = IntentMapper()
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize metrics tracking
        self.metrics = {
            'accuracy': [],
            'precision': [],
            'recall': [],
            'f1_score': [],
            'inference_time': [],
            'memory_usage': [],
            'confidence_scores': [],
            'throughput': []
        }
    
    def register_model(self, name: str, model_instance: Any, description: str = ""):
        """
        Register a model for evaluation.
        
        Args:
            name: Unique identifier for the model
            model_instance: The model object with a classify_intent method
            description: Optional description of the model
        """
        self.models[name] = {
            'instance': model_instance,
            'description': description,
            'registered_at': datetime.now().isoformat()
        }
        print(f"✅ Registered model: {name}")
    
    def load_benchmark_data(self, data_path: str = None, data: List[Dict] = None):
        """
        Load benchmark dataset for evaluation.
        
        Args:
            data_path: Path to JSON file containing test data
            data: Direct list of test cases
        """
        if data_path:
            with open(data_path, 'r', encoding='utf-8') as f:
                self.benchmark_data = json.load(f)
        elif data:
            self.benchmark_data = data
        else:
            # Create default benchmark data
            self.benchmark_data = self._create_default_benchmark()
        
        print(f"📊 Loaded {len(self.benchmark_data)} test cases")
    
    def _create_default_benchmark(self) -> List[Dict]:
        """
        Create a default benchmark dataset for testing.
        """
        return [
            {"text": "Hello, how are you?", "expected_intent": "greeting", "confidence_threshold": 0.8},
            {"text": "Hi there", "expected_intent": "greeting", "confidence_threshold": 0.8},
            {"text": "Good morning", "expected_intent": "greeting", "confidence_threshold": 0.8},
            {"text": "Is anyone available to help?", "expected_intent": "agent_availability", "confidence_threshold": 0.85},
            {"text": "Can I speak to an agent?", "expected_intent": "agent_availability", "confidence_threshold": 0.85},
            {"text": "I need to talk to someone", "expected_intent": "agent_availability", "confidence_threshold": 0.85},
            {"text": "I want to book an appointment", "expected_intent": "appointment_booking", "confidence_threshold": 0.9},
            {"text": "Schedule a meeting", "expected_intent": "appointment_booking", "confidence_threshold": 0.9},
            {"text": "Can you give them a message", "expected_intent": "message_taking", "confidence_threshold": 0.8},
            {"text": "Leave a message", "expected_intent": "message_taking", "confidence_threshold": 0.8},
            {"text": "What are your hours?", "expected_intent": "information_request", "confidence_threshold": 0.8},
            {"text": "When are you open?", "expected_intent": "information_request", "confidence_threshold": 0.8},
            {"text": "I have a complaint", "expected_intent": "complaint", "confidence_threshold": 0.9},
            {"text": "I'm not satisfied", "expected_intent": "complaint", "confidence_threshold": 0.85},
            {"text": "Thank you, goodbye", "expected_intent": "goodbye", "confidence_threshold": 0.8},
            {"text": "Have a nice day", "expected_intent": "goodbye", "confidence_threshold": 0.8}
        ]
    
    def evaluate_model(self, model_name: str, verbose: bool = True) -> Dict[str, Any]:
        """
        Evaluate a single model against the benchmark dataset.
        
        Args:
            model_name: Name of the registered model to evaluate
            verbose: Whether to print progress information
        
        Returns:
            Dictionary containing evaluation results
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not registered")
        
        if not self.benchmark_data:
            raise ValueError("No benchmark data loaded. Call load_benchmark_data() first")
        
        model = self.models[model_name]['instance']
        results = {
            'model_name': model_name,
            'timestamp': datetime.now().isoformat(),
            'total_samples': len(self.benchmark_data),
            'predictions': [],
            'true_labels': [],
            'confidence_scores': [],
            'inference_times': [],
            'memory_usage': []
        }
        
        if verbose:
            print(f"🔄 Evaluating model: {model_name}")
        
        # Track initial memory usage
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        for i, test_case in enumerate(self.benchmark_data):
            if verbose and i % 5 == 0:
                print(f"  Progress: {i+1}/{len(self.benchmark_data)}")
            
            # Measure inference time
            start_time = time.time()
            
            try:
                # Call model's classify_intent method
                if hasattr(model, 'classify_intent'):
                    prediction_result = model.classify_intent(test_case['text'])
                    
                    # Handle different return formats
                    if isinstance(prediction_result, dict):
                        predicted_intent = prediction_result.get('intent', 'unknown')
                        confidence = prediction_result.get('confidence', 0.0)
                    elif isinstance(prediction_result, tuple):
                        predicted_intent, confidence = prediction_result
                    else:
                        predicted_intent = str(prediction_result)
                        confidence = 1.0
                else:
                    # Fallback for models without classify_intent method
                    predicted_intent = 'unknown'
                    confidence = 0.0
                
                inference_time = time.time() - start_time
                
                # Track memory usage
                current_memory = process.memory_info().rss / 1024 / 1024  # MB
                memory_delta = current_memory - initial_memory
                
                # Store results
                results['predictions'].append(predicted_intent)
                results['true_labels'].append(test_case['expected_intent'])
                results['confidence_scores'].append(confidence)
                results['inference_times'].append(inference_time)
                results['memory_usage'].append(memory_delta)
                
            except Exception as e:
                if verbose:
                    print(f"  ⚠️ Error processing sample {i}: {e}")
                results['predictions'].append('error')
                results['true_labels'].append(test_case['expected_intent'])
                results['confidence_scores'].append(0.0)
                results['inference_times'].append(0.0)
                results['memory_usage'].append(0.0)
        
        # Calculate aggregate metrics
        results.update(self._calculate_metrics(results))
        
        # Store results
        self.results.append(results)
        
        if verbose:
            print(f"✅ Evaluation complete for {model_name}")
            self._print_results_summary(results)
        
        return {
            **results,
            'exact_accuracy': results.get('accuracy', 0),
            'fuzzy_accuracy': results.get('fuzzy_accuracy', 0),
            'exact_matches': sum(1 for p, t in zip(results['predictions'], results['true_labels']) if p == t),
            'fuzzy_matches': sum(1 for p, t in zip(results['predictions'], results['true_labels']) if p == t or self.intent_mapper.fuzzy_match_intent(p, t)),
            'total_predictions': len(results['predictions'])
        }
    
    def _calculate_metrics(self, results: Dict) -> Dict[str, float]:
        """
        Calculate performance metrics from evaluation results.
        """
        predictions = results['predictions']
        true_labels = results['true_labels']
        confidence_scores = results['confidence_scores']
        inference_times = results['inference_times']
        memory_usage = results['memory_usage']
        
        # Filter out error cases
        valid_indices = [i for i, pred in enumerate(predictions) if pred != 'error']
        valid_predictions = [predictions[i] for i in valid_indices]
        valid_true_labels = [true_labels[i] for i in valid_indices]
        valid_confidence = [confidence_scores[i] for i in valid_indices]
        valid_times = [inference_times[i] for i in valid_indices]
        
        metrics = {}
        
        if valid_predictions:
            # Calculate standard accuracy
            metrics['accuracy'] = accuracy_score(valid_true_labels, valid_predictions)
            
            # Calculate fuzzy accuracy using intent mapper
            fuzzy_correct = 0
            for pred, true in zip(valid_predictions, valid_true_labels):
                if pred == true or self.intent_mapper.fuzzy_match_intent(pred, true):
                    fuzzy_correct += 1
            metrics['fuzzy_accuracy'] = fuzzy_correct / len(valid_predictions) if valid_predictions else 0
            
            # Precision, Recall, F1
            precision, recall, f1, _ = precision_recall_fscore_support(
                valid_true_labels, valid_predictions, average='weighted', zero_division=0
            )
            metrics['precision'] = precision
            metrics['recall'] = recall
            metrics['f1_score'] = f1
            
            # Confidence metrics
            metrics['avg_confidence'] = np.mean(valid_confidence)
            metrics['min_confidence'] = np.min(valid_confidence)
            metrics['max_confidence'] = np.max(valid_confidence)
            metrics['confidence_std'] = np.std(valid_confidence)
            
            # Speed metrics
            metrics['avg_inference_time'] = np.mean(valid_times) * 1000  # Convert to ms
            metrics['min_inference_time'] = np.min(valid_times) * 1000
            metrics['max_inference_time'] = np.max(valid_times) * 1000
            metrics['throughput'] = 1.0 / np.mean(valid_times) if np.mean(valid_times) > 0 else 0
            
            # Memory metrics
            metrics['avg_memory_usage'] = np.mean(memory_usage)
            metrics['max_memory_usage'] = np.max(memory_usage)
            
            # Error rate
            metrics['error_rate'] = (len(predictions) - len(valid_predictions)) / len(predictions)
        else:
            # All predictions failed
            metrics = {key: 0.0 for key in [
                'accuracy', 'precision', 'recall', 'f1_score',
                'avg_confidence', 'min_confidence', 'max_confidence', 'confidence_std',
                'avg_inference_time', 'min_inference_time', 'max_inference_time', 'throughput',
                'avg_memory_usage', 'max_memory_usage'
            ]}
            metrics['error_rate'] = 1.0
        
        return metrics
    
    def _print_results_summary(self, results: Dict):
        """
        Print a summary of evaluation results.
        """
        print(f"\n📊 Results Summary for {results['model_name']}:")
        print(f"  Accuracy: {results['accuracy']:.3f}")
        print(f"  F1 Score: {results['f1_score']:.3f}")
        print(f"  Avg Confidence: {results['avg_confidence']:.3f}")
        print(f"  Avg Inference Time: {results['avg_inference_time']:.2f}ms")
        print(f"  Throughput: {results['throughput']:.1f} req/sec")
        print(f"  Error Rate: {results['error_rate']:.3f}")
    
    def compare_models(self, model_names: List[str] = None) -> pd.DataFrame:
        """
        Compare multiple models and return a comparison DataFrame.
        
        Args:
            model_names: List of model names to compare. If None, compare all evaluated models.
        
        Returns:
            DataFrame with comparison results
        """
        if not self.results:
            raise ValueError("No evaluation results available. Run evaluate_model() first.")
        
        if model_names is None:
            model_names = [result['model_name'] for result in self.results]
        
        comparison_data = []
        
        for result in self.results:
            if result['model_name'] in model_names:
                comparison_data.append({
                    'Model': result['model_name'],
                    'Accuracy': result['accuracy'],
                    'Precision': result['precision'],
                    'Recall': result['recall'],
                    'F1 Score': result['f1_score'],
                    'Avg Confidence': result['avg_confidence'],
                    'Avg Inference Time (ms)': result['avg_inference_time'],
                    'Throughput (req/sec)': result['throughput'],
                    'Memory Usage (MB)': result['avg_memory_usage'],
                    'Error Rate': result['error_rate']
                })
        
        df = pd.DataFrame(comparison_data)
        return df.round(3)
    
    def generate_report(self, output_file: str = None) -> str:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            output_file: Optional file path to save the report
        
        Returns:
            Report content as string
        """
        if not self.results:
            return "No evaluation results available."
        
        report_lines = [
            "# NLU Model Evaluation Report",
            f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Total models evaluated: {len(self.results)}",
            f"Benchmark dataset size: {len(self.benchmark_data)} samples",
            "",
            "## Model Comparison",
            ""
        ]
        
        # Add comparison table
        comparison_df = self.compare_models()
        report_lines.append(comparison_df.to_string(index=False))
        report_lines.append("")
        
        # Add detailed results for each model
        report_lines.append("## Detailed Results")
        report_lines.append("")
        
        for result in self.results:
            report_lines.extend([
                f"### {result['model_name']}",
                f"- **Accuracy**: {result['accuracy']:.3f}",
                f"- **Precision**: {result['precision']:.3f}",
                f"- **Recall**: {result['recall']:.3f}",
                f"- **F1 Score**: {result['f1_score']:.3f}",
                f"- **Average Confidence**: {result['avg_confidence']:.3f}",
                f"- **Average Inference Time**: {result['avg_inference_time']:.2f}ms",
                f"- **Throughput**: {result['throughput']:.1f} requests/second",
                f"- **Memory Usage**: {result['avg_memory_usage']:.2f}MB",
                f"- **Error Rate**: {result['error_rate']:.3f}",
                ""
            ])
        
        report_content = "\n".join(report_lines)
        
        if output_file:
            output_path = os.path.join(self.output_dir, output_file)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            print(f"📄 Report saved to: {output_path}")
        
        return report_content
    
    def save_results(self, filename: str = None):
        """
        Save evaluation results to JSON file.
        
        Args:
            filename: Optional filename. If None, uses timestamp.
        """
        if not filename:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"evaluation_results_{timestamp}.json"
        
        output_path = os.path.join(self.output_dir, filename)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({
                'evaluation_metadata': {
                    'timestamp': datetime.now().isoformat(),
                    'total_models': len(self.results),
                    'benchmark_size': len(self.benchmark_data)
                },
                'results': self.results,
                'benchmark_data': self.benchmark_data
            }, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Results saved to: {output_path}")
    
    def plot_comparison(self, metrics: List[str] = None, save_plot: bool = True):
        """
        Create visualization plots comparing model performance.
        
        Args:
            metrics: List of metrics to plot. If None, plots key metrics.
            save_plot: Whether to save the plot to file
        """
        if not self.results:
            print("No results to plot")
            return
        
        if metrics is None:
            metrics = ['accuracy', 'f1_score', 'avg_inference_time', 'throughput']
        
        comparison_df = self.compare_models()
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('NLU Model Performance Comparison', fontsize=16)
        
        # Plot accuracy
        if 'accuracy' in comparison_df.columns:
            axes[0, 0].bar(comparison_df['Model'], comparison_df['Accuracy'])
            axes[0, 0].set_title('Accuracy Comparison')
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot F1 score
        if 'F1 Score' in comparison_df.columns:
            axes[0, 1].bar(comparison_df['Model'], comparison_df['F1 Score'])
            axes[0, 1].set_title('F1 Score Comparison')
            axes[0, 1].set_ylabel('F1 Score')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot inference time
        if 'Avg Inference Time (ms)' in comparison_df.columns:
            axes[1, 0].bar(comparison_df['Model'], comparison_df['Avg Inference Time (ms)'])
            axes[1, 0].set_title('Average Inference Time')
            axes[1, 0].set_ylabel('Time (ms)')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot throughput
        if 'Throughput (req/sec)' in comparison_df.columns:
            axes[1, 1].bar(comparison_df['Model'], comparison_df['Throughput (req/sec)'])
            axes[1, 1].set_title('Throughput Comparison')
            axes[1, 1].set_ylabel('Requests/Second')
            axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = os.path.join(self.output_dir, 'model_comparison.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📊 Plot saved to: {plot_path}")
        
        plt.show()

# Example usage and testing
if __name__ == "__main__":
    # Create evaluator instance
    evaluator = ModelEvaluator()
    
    # Load default benchmark data
    evaluator.load_benchmark_data()
    
    print("🚀 Model Evaluation Framework initialized!")
    print(f"📊 Loaded {len(evaluator.benchmark_data)} test cases")
    print("\nReady to register and evaluate models.")
    print("\nExample usage:")
    print("  evaluator.register_model('my_model', model_instance)")
    print("  results = evaluator.evaluate_model('my_model')")
    print("  comparison = evaluator.compare_models()")
    print("  evaluator.generate_report('evaluation_report.md')")