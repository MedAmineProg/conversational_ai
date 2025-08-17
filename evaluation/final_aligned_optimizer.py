#!/usr/bin/env python3
"""
Final Aligned Optimizer
Trains on properly aligned dataset to achieve 80%+ accuracy target
"""

import json
import numpy as np
from datetime import datetime
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV
from collections import Counter
import pickle
import re

class FinalAlignedOptimizer:
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent
        self.results_dir = self.base_dir / "evaluation_results"
        
        # Load benchmark intents for evaluation
        with open(self.base_dir / "benchmark_dataset.json", 'r') as f:
            self.benchmark_data = json.load(f)
            
    def load_aligned_training_data(self):
        """Load the most recent aligned training data"""
        pattern = "aligned_training_data_*.json"
        files = list(self.results_dir.glob(pattern))
        
        if not files:
            raise FileNotFoundError("No aligned training data found. Run intent_alignment_mapper.py first.")
            
        latest_file = max(files, key=lambda x: x.stat().st_mtime)
        print(f"📂 Loading aligned training data: {latest_file.name}")
        
        with open(latest_file, 'r') as f:
            dataset = json.load(f)
            
        return dataset['training_data'], dataset
        
    def create_benchmark_test_samples(self):
        """Create test samples from benchmark dataset"""
        test_samples = []
        
        # Handle the benchmark dataset structure
        if 'established_intents' in self.benchmark_data:
            intents_data = self.benchmark_data['established_intents']
        else:
            intents_data = self.benchmark_data
            
        for intent, intent_data in intents_data.items():
            examples = intent_data['examples']
            
            # Use all examples for comprehensive testing
            for example in examples:
                test_samples.append({
                    'text': example,
                    'intent': intent
                })
                
        print(f"📊 Created {len(test_samples)} benchmark test samples")
        
        # Show distribution
        test_counts = Counter([sample['intent'] for sample in test_samples])
        print(f"📊 Test sample distribution:")
        for intent, count in test_counts.most_common():
            print(f"  {intent}: {count}")
            
        return test_samples
        
    def extract_enhanced_features(self, texts):
        """Extract enhanced features for better classification"""
        print("🔧 Extracting enhanced features...")
        
        # TF-IDF features
        tfidf = TfidfVectorizer(
            max_features=2000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            stop_words='english',
            sublinear_tf=True
        )
        
        tfidf_features = tfidf.fit_transform(texts)
        
        # Pattern-based features
        pattern_features = []
        
        for text in texts:
            features = []
            text_lower = text.lower()
            
            # Length features
            features.append(len(text.split()))  # Word count
            features.append(len(text))  # Character count
            
            # Question patterns
            features.append(1 if '?' in text else 0)
            features.append(1 if text_lower.startswith(('what', 'how', 'when', 'where', 'why', 'who')) else 0)
            
            # Urgency patterns
            urgency_words = ['urgent', 'emergency', 'asap', 'immediately', 'help', 'problem']
            features.append(sum(1 for word in urgency_words if word in text_lower))
            
            # Politeness patterns
            polite_words = ['please', 'thank', 'sorry', 'excuse', 'appreciate']
            features.append(sum(1 for word in polite_words if word in text_lower))
            
            # Appointment patterns
            appointment_words = ['appointment', 'schedule', 'book', 'meeting', 'time', 'date']
            features.append(sum(1 for word in appointment_words if word in text_lower))
            
            # Agent request patterns
            agent_words = ['agent', 'representative', 'person', 'human', 'speak', 'talk']
            features.append(sum(1 for word in agent_words if word in text_lower))
            
            # Technical patterns
            tech_words = ['technical', 'support', 'issue', 'problem', 'error', 'bug', 'fix']
            features.append(sum(1 for word in tech_words if word in text_lower))
            
            # Transfer patterns
            transfer_words = ['transfer', 'department', 'forward', 'redirect', 'connect']
            features.append(sum(1 for word in transfer_words if word in text_lower))
            
            # Message patterns
            message_words = ['message', 'leave', 'voicemail', 'callback', 'call back']
            features.append(sum(1 for word in message_words if word in text_lower))
            
            # Complaint patterns
            complaint_words = ['complaint', 'complain', 'unhappy', 'dissatisfied', 'angry', 'frustrated']
            features.append(sum(1 for word in complaint_words if word in text_lower))
            
            pattern_features.append(features)
            
        pattern_features = np.array(pattern_features)
        
        # Combine features
        from scipy.sparse import hstack, csr_matrix
        combined_features = hstack([tfidf_features, csr_matrix(pattern_features)])
        
        print(f"📊 Feature extraction complete:")
        print(f"  TF-IDF features: {tfidf_features.shape[1]}")
        print(f"  Pattern features: {pattern_features.shape[1]}")
        print(f"  Combined features: {combined_features.shape[1]}")
        
        return combined_features, tfidf
        
    def train_optimized_classifier(self, X_train, y_train):
        """Train optimized Random Forest classifier with hyperparameter tuning"""
        print("🌲 Training optimized classifier...")
        
        # Calculate class weights for imbalanced data
        class_counts = Counter(y_train)
        total_samples = len(y_train)
        class_weights = {}
        
        for intent, count in class_counts.items():
            # Inverse frequency weighting with smoothing
            weight = total_samples / (len(class_counts) * count)
            class_weights[intent] = min(weight, 3.0)  # Cap at 3.0 to avoid extreme weights
            
        print(f"📊 Class weights:")
        for intent, weight in sorted(class_weights.items()):
            print(f"  {intent}: {weight:.2f}")
            
        # Hyperparameter tuning
        param_grid = {
            'n_estimators': [150, 200, 250],
            'max_depth': [15, 20, 25],
            'min_samples_split': [2, 4, 6],
            'min_samples_leaf': [1, 2, 3],
            'max_features': ['sqrt', 'log2']
        }
        
        base_classifier = RandomForestClassifier(
            class_weight=class_weights,
            random_state=42,
            n_jobs=-1
        )
        
        print("🔍 Performing hyperparameter tuning...")
        grid_search = GridSearchCV(
            base_classifier,
            param_grid,
            cv=3,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"🎯 Best parameters: {grid_search.best_params_}")
        print(f"🎯 Best CV score: {grid_search.best_score_:.3f}")
        
        return grid_search.best_estimator_
        
    def evaluate_classifier(self, classifier, tfidf, test_samples):
        """Evaluate classifier on benchmark test samples"""
        print("📊 Evaluating classifier...")
        
        # Prepare test data
        test_texts = [sample['text'] for sample in test_samples]
        test_labels = [sample['intent'] for sample in test_samples]
        
        # Extract features
        test_tfidf = tfidf.transform(test_texts)
        
        # Pattern features for test data
        pattern_features = []
        for text in test_texts:
            features = []
            text_lower = text.lower()
            
            # Same pattern extraction as training
            features.append(len(text.split()))
            features.append(len(text))
            features.append(1 if '?' in text else 0)
            features.append(1 if text_lower.startswith(('what', 'how', 'when', 'where', 'why', 'who')) else 0)
            
            urgency_words = ['urgent', 'emergency', 'asap', 'immediately', 'help', 'problem']
            features.append(sum(1 for word in urgency_words if word in text_lower))
            
            polite_words = ['please', 'thank', 'sorry', 'excuse', 'appreciate']
            features.append(sum(1 for word in polite_words if word in text_lower))
            
            appointment_words = ['appointment', 'schedule', 'book', 'meeting', 'time', 'date']
            features.append(sum(1 for word in appointment_words if word in text_lower))
            
            agent_words = ['agent', 'representative', 'person', 'human', 'speak', 'talk']
            features.append(sum(1 for word in agent_words if word in text_lower))
            
            tech_words = ['technical', 'support', 'issue', 'problem', 'error', 'bug', 'fix']
            features.append(sum(1 for word in tech_words if word in text_lower))
            
            transfer_words = ['transfer', 'department', 'forward', 'redirect', 'connect']
            features.append(sum(1 for word in transfer_words if word in text_lower))
            
            message_words = ['message', 'leave', 'voicemail', 'callback', 'call back']
            features.append(sum(1 for word in message_words if word in text_lower))
            
            complaint_words = ['complaint', 'complain', 'unhappy', 'dissatisfied', 'angry', 'frustrated']
            features.append(sum(1 for word in complaint_words if word in text_lower))
            
            pattern_features.append(features)
            
        pattern_features = np.array(pattern_features)
        
        # Combine features
        from scipy.sparse import hstack, csr_matrix
        X_test = hstack([test_tfidf, csr_matrix(pattern_features)])
        
        # Make predictions
        predictions = classifier.predict(X_test)
        probabilities = classifier.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, predictions)
        avg_confidence = np.mean(np.max(probabilities, axis=1))
        f1_weighted = f1_score(test_labels, predictions, average='weighted')
        
        print(f"\n📊 Final Results:")
        print(f"  Accuracy: {accuracy:.3f} ({accuracy:.1%})")
        print(f"  F1-weighted: {f1_weighted:.3f}")
        print(f"  Avg Confidence: {avg_confidence:.3f}")
        print(f"  Test samples: {len(test_samples)}")
        
        # Detailed classification report
        report = classification_report(test_labels, predictions, output_dict=True, zero_division=0)
        
        print(f"\n📊 Per-Class Performance:")
        for intent in sorted(set(test_labels)):
            if intent in report:
                metrics = report[intent]
                print(f"  {intent}: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}, Support={metrics['support']}")
                
        # Target achievement check
        if accuracy >= 0.80:
            print(f"\n🎉 TARGET ACHIEVED! {accuracy:.1%} >= 80%")
        else:
            gap = (0.80 - accuracy) * 100
            print(f"\n📊 Progress: {accuracy:.1%} / 80% (need {gap:.1f}% more)")
            
        return {
            'accuracy': accuracy,
            'f1_weighted': f1_weighted,
            'average_confidence': avg_confidence,
            'classification_report': report,
            'predictions': predictions.tolist(),
            'true_labels': test_labels,
            'test_samples': len(test_samples)
        }
        
    def save_results(self, results, classifier, tfidf, dataset_info):
        """Save results and trained model"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save results
        results_file = self.results_dir / f"final_aligned_results_{timestamp}.json"
        
        final_results = {
            'optimization_completed': datetime.now().isoformat(),
            'dataset_info': dataset_info,
            'results': results,
            'target_achieved': results['accuracy'] >= 0.80
        }
        
        with open(results_file, 'w') as f:
            json.dump(final_results, f, indent=2)
            
        # Save model
        model_file = self.results_dir / f"final_aligned_model_{timestamp}.pkl"
        
        model_data = {
            'classifier': classifier,
            'tfidf_vectorizer': tfidf,
            'timestamp': timestamp,
            'accuracy': results['accuracy']
        }
        
        with open(model_file, 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"\n✅ Results saved to: {results_file}")
        print(f"✅ Model saved to: {model_file}")
        
        return results_file, model_file
        
    def run_final_optimization(self):
        """Run the complete final optimization process"""
        print("🚀 Starting Final Aligned Optimization...")
        
        # Load aligned training data
        training_data, dataset_info = self.load_aligned_training_data()
        print(f"📊 Loaded {len(training_data)} aligned training samples")
        
        # Create benchmark test samples
        test_samples = self.create_benchmark_test_samples()
        
        # Prepare training data
        train_texts = [sample['text'] for sample in training_data]
        train_labels = [sample['intent'] for sample in training_data]
        
        print(f"\n📊 Training data distribution:")
        train_counts = Counter(train_labels)
        for intent, count in train_counts.most_common():
            print(f"  {intent}: {count}")
            
        # Extract features
        X_train, tfidf = self.extract_enhanced_features(train_texts)
        
        # Train optimized classifier
        classifier = self.train_optimized_classifier(X_train, train_labels)
        
        # Evaluate on benchmark test samples
        results = self.evaluate_classifier(classifier, tfidf, test_samples)
        
        # Save results and model
        results_file, model_file = self.save_results(results, classifier, tfidf, dataset_info)
        
        print(f"\n🎉 Final optimization complete!")
        print(f"📁 Results: {results_file}")
        print(f"📁 Model: {model_file}")
        
        return results

if __name__ == "__main__":
    optimizer = FinalAlignedOptimizer()
    results = optimizer.run_final_optimization()