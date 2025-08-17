#!/usr/bin/env python3
"""
Model Validation Test
Tests the successful 74% model to understand evaluation discrepancies
"""

import json
import numpy as np
import pickle
from datetime import datetime
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
from collections import Counter

class ModelValidationTest:
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent
        self.results_dir = self.base_dir / "evaluation_results"
        
        # Load benchmark intents for evaluation
        with open(self.base_dir / "benchmark_dataset.json", 'r') as f:
            self.benchmark_data = json.load(f)
            
    def load_successful_model(self):
        """Load the successful 74% model"""
        model_file = self.results_dir / "advanced_model_20250815_160359.pkl"
        
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")
            
        print(f"📂 Loading successful model: {model_file.name}")
        
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
            
        return model_data['classifier'], model_data['tfidf']
        
    def create_test_samples(self):
        """Create test samples from benchmark intents"""
        test_samples = []
        
        # Handle the benchmark dataset structure with 'established_intents'
        if 'established_intents' in self.benchmark_data:
            intents_data = self.benchmark_data['established_intents']
        else:
            intents_data = self.benchmark_data
            
        for intent, intent_data in intents_data.items():
            examples = intent_data['examples'][:10]  # Use 10 examples per intent
            
            for example in examples:
                test_samples.append({
                    'text': example,
                    'intent': intent
                })
                
        print(f"📊 Created {len(test_samples)} test samples from benchmark intents")
        return test_samples
        
    def load_original_test_data(self):
        """Load the original test data that achieved 74% accuracy"""
        results_file = self.results_dir / "advanced_strategy1_results_20250815_160359.json"
        
        with open(results_file, 'r') as f:
            results = json.load(f)
            
        # Extract test data from results
        predictions = results['results']['predictions']
        true_labels = results['results'].get('true_labels', [])
        
        print(f"📊 Loaded original test data: {len(predictions)} predictions")
        return predictions, true_labels
        
    def test_model_consistency(self, classifier, tfidf):
        """Test model consistency with different test sets"""
        print("🔍 Testing model consistency...")
        
        # Test 1: Benchmark test samples
        benchmark_samples = self.create_test_samples()
        benchmark_texts = [sample['text'] for sample in benchmark_samples]
        benchmark_labels = [sample['intent'] for sample in benchmark_samples]
        
        # Extract features for benchmark test
        benchmark_features = tfidf.transform(benchmark_texts)
        benchmark_predictions = classifier.predict(benchmark_features)
        benchmark_accuracy = accuracy_score(benchmark_labels, benchmark_predictions)
        
        print(f"\n📊 Benchmark Test Results:")
        print(f"  Accuracy: {benchmark_accuracy:.3f}")
        print(f"  Samples: {len(benchmark_samples)}")
        print(f"  Unique intents in test: {len(set(benchmark_labels))}")
        print(f"  Unique intents predicted: {len(set(benchmark_predictions))}")
        
        # Show class distribution
        print(f"\n📈 Test Label Distribution:")
        label_counts = Counter(benchmark_labels)
        for intent, count in label_counts.most_common():
            print(f"  {intent}: {count}")
            
        print(f"\n📈 Prediction Distribution:")
        pred_counts = Counter(benchmark_predictions)
        for intent, count in pred_counts.most_common():
            print(f"  {intent}: {count}")
            
        # Check for intent mismatches
        test_intents = set(benchmark_labels)
        model_classes = set(classifier.classes_)
        
        print(f"\n🔍 Intent Analysis:")
        print(f"  Test intents: {sorted(test_intents)}")
        print(f"  Model classes: {sorted(model_classes)}")
        print(f"  Missing from model: {test_intents - model_classes}")
        print(f"  Extra in model: {model_classes - test_intents}")
        
        # Detailed classification report
        report = classification_report(benchmark_labels, benchmark_predictions, output_dict=True, zero_division=0)
        
        print(f"\n📊 Per-Class Performance:")
        for intent in sorted(test_intents):
            if intent in report:
                metrics = report[intent]
                print(f"  {intent}: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}, Support={metrics['support']}")
            else:
                print(f"  {intent}: NOT FOUND IN PREDICTIONS")
                
        return {
            'benchmark_accuracy': benchmark_accuracy,
            'benchmark_samples': len(benchmark_samples),
            'test_intents': sorted(test_intents),
            'model_classes': sorted(model_classes),
            'missing_intents': sorted(test_intents - model_classes),
            'extra_classes': sorted(model_classes - test_intents),
            'classification_report': report
        }
        
    def run_validation_test(self):
        """Run the complete validation test"""
        print("🚀 Starting Model Validation Test...")
        
        # Load successful model
        classifier, tfidf = self.load_successful_model()
        
        # Test model consistency
        results = self.test_model_consistency(classifier, tfidf)
        
        # Save validation results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = self.results_dir / f"model_validation_test_{timestamp}.json"
        
        validation_results = {
            'validation_completed': datetime.now().isoformat(),
            'model_file': 'advanced_model_20250815_160359.pkl',
            'validation_results': results
        }
        
        with open(results_file, 'w') as f:
            json.dump(validation_results, f, indent=2)
            
        print(f"\n✅ Validation test complete!")
        print(f"📁 Results saved to: {results_file}")
        
        return results

if __name__ == "__main__":
    validator = ModelValidationTest()
    results = validator.run_validation_test()