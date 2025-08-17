#!/usr/bin/env python3
"""
Final Tuning Optimizer for Strategy 1
Targets the remaining 6% accuracy gap to reach 80%+ target
Focuses on transfer_request (0% F1) and technical_support (low recall)
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import pickle
import re
from collections import Counter

class FinalTuningOptimizer:
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent
        self.results_dir = self.base_dir / "evaluation_results"
        self.results_dir.mkdir(exist_ok=True)
        
        # Load benchmark intents for evaluation
        with open(self.base_dir / "benchmark_dataset.json", 'r') as f:
            self.benchmark_data = json.load(f)
            
    def load_latest_training_data(self):
        """Load the most recent fixed training data"""
        pattern = "fixed_training_data_*.json"
        files = list(self.results_dir.glob(pattern))
        
        if not files:
            pattern = "enhanced_balanced_training_data_*.json"
            files = list(self.results_dir.glob(pattern))
            
        if not files:
            raise FileNotFoundError("No training data found")
            
        latest_file = max(files, key=lambda x: x.stat().st_mtime)
        print(f"📂 Loading training data: {latest_file.name}")
        
        with open(latest_file, 'r') as f:
            dataset = json.load(f)
            
        if isinstance(dataset, dict) and 'training_data' in dataset:
            return dataset['training_data'], dataset.get('metadata', {})
        else:
            return dataset, {}
            
    def create_targeted_balanced_dataset(self, training_data):
        """Create a dataset with special focus on problematic classes"""
        print("🎯 Creating targeted balanced dataset...")
        
        # Separate by intent
        intent_samples = {}
        for sample in training_data:
            intent = sample['intent']
            if intent not in intent_samples:
                intent_samples[intent] = []
            intent_samples[intent].append(sample)
            
        print(f"Original class distribution: {Counter([s['intent'] for s in training_data])}")
        
        # Special multipliers for problematic classes
        targeted_multipliers = {
            'transfer_request': 4.0,  # Boost heavily (0% F1)
            'technical_support': 3.5,  # Boost significantly (low recall)
            'agent_availability': 2.5,  # Moderate boost (56% F1)
            'complaint': 2.0,
            'emergency': 2.0,
            'information_request': 1.8,
            'appointment_booking': 1.5,  # Already performing well
            'message_taking': 1.5,     # Already performing well
            'greeting': 1.2,
            'goodbye': 1.2
        }
        
        balanced_samples = []
        
        for intent, samples in intent_samples.items():
            multiplier = targeted_multipliers.get(intent, 1.5)
            target_count = int(len(samples) * multiplier)
            
            # Oversample by repeating samples
            current_samples = samples.copy()
            while len(current_samples) < target_count:
                current_samples.extend(samples)
            
            # Trim to exact target
            current_samples = current_samples[:target_count]
            balanced_samples.extend(current_samples)
            
        print(f"Balanced class distribution: {Counter([s['intent'] for s in balanced_samples])}")
        print(f"Dataset size: {len(balanced_samples)} (was {len(training_data)})")
        
        return balanced_samples
        
    def extract_enhanced_features(self, texts):
        """Extract enhanced features with focus on problematic patterns"""
        print("🔧 Extracting enhanced features...")
        
        # TF-IDF with optimized parameters
        tfidf = TfidfVectorizer(
            max_features=2000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            stop_words='english',
            lowercase=True,
            strip_accents='ascii'
        )
        
        tfidf_features = tfidf.fit_transform(texts)
        
        # Enhanced pattern features for problematic classes
        pattern_features = []
        for text in texts:
            features = []
            text_lower = text.lower()
            
            # Transfer request patterns
            transfer_patterns = [
                r'transfer|connect|put me through|speak to|talk to',
                r'department|manager|supervisor|specialist',
                r'someone else|another person|different person'
            ]
            features.extend([len(re.findall(pattern, text_lower)) for pattern in transfer_patterns])
            
            # Technical support patterns
            tech_patterns = [
                r'technical|tech|support|help|issue|problem',
                r'not working|broken|error|bug|glitch',
                r'fix|repair|troubleshoot|resolve'
            ]
            features.extend([len(re.findall(pattern, text_lower)) for pattern in tech_patterns])
            
            # Agent availability patterns
            availability_patterns = [
                r'available|free|busy|open|closed',
                r'hours|time|when|schedule',
                r'speak|talk|call|contact'
            ]
            features.extend([len(re.findall(pattern, text_lower)) for pattern in availability_patterns])
            
            # General features
            features.extend([
                len(text),
                len(text.split()),
                text.count('?'),
                text.count('!'),
                len(re.findall(r'[A-Z]', text))
            ])
            
            pattern_features.append(features)
            
        pattern_features = np.array(pattern_features)
        
        # Combine features
        from scipy.sparse import hstack, csr_matrix
        combined_features = hstack([tfidf_features, csr_matrix(pattern_features)])
        
        print(f"✅ Extracted {combined_features.shape[1]} combined features")
        return combined_features, tfidf
        
    def train_ensemble_classifier(self, X_train, y_train):
        """Train an ensemble classifier optimized for problematic classes"""
        print("🎯 Training targeted ensemble classifier...")
        
        # Individual classifiers with different strengths
        rf_classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=3,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42
        )
        
        lr_classifier = LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        )
        
        svm_classifier = SVC(
            class_weight='balanced',
            probability=True,
            random_state=42
        )
        
        # Create ensemble with weighted voting
        ensemble = VotingClassifier(
            estimators=[
                ('rf', rf_classifier),
                ('lr', lr_classifier),
                ('svm', svm_classifier)
            ],
            voting='soft',
            weights=[2, 1, 1]  # Give more weight to Random Forest
        )
        
        ensemble.fit(X_train, y_train)
        print("✅ Ensemble training complete")
        
        return ensemble
        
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
        
    def evaluate_classifier(self, classifier, tfidf, test_samples):
        """Evaluate the classifier with detailed metrics"""
        print("📊 Evaluating classifier...")
        
        test_texts = [sample['text'] for sample in test_samples]
        test_labels = [sample['intent'] for sample in test_samples]
        
        # Extract features for test data
        test_tfidf = tfidf.transform(test_texts)
        
        # Enhanced pattern features for test data
        test_pattern_features = []
        for text in test_texts:
            features = []
            text_lower = text.lower()
            
            # Same pattern extraction as training
            transfer_patterns = [
                r'transfer|connect|put me through|speak to|talk to',
                r'department|manager|supervisor|specialist',
                r'someone else|another person|different person'
            ]
            features.extend([len(re.findall(pattern, text_lower)) for pattern in transfer_patterns])
            
            tech_patterns = [
                r'technical|tech|support|help|issue|problem',
                r'not working|broken|error|bug|glitch',
                r'fix|repair|troubleshoot|resolve'
            ]
            features.extend([len(re.findall(pattern, text_lower)) for pattern in tech_patterns])
            
            availability_patterns = [
                r'available|free|busy|open|closed',
                r'hours|time|when|schedule',
                r'speak|talk|call|contact'
            ]
            features.extend([len(re.findall(pattern, text_lower)) for pattern in availability_patterns])
            
            features.extend([
                len(text),
                len(text.split()),
                text.count('?'),
                text.count('!'),
                len(re.findall(r'[A-Z]', text))
            ])
            
            test_pattern_features.append(features)
            
        test_pattern_features = np.array(test_pattern_features)
        
        # Combine test features
        from scipy.sparse import hstack, csr_matrix
        X_test = hstack([test_tfidf, csr_matrix(test_pattern_features)])
        
        # Make predictions
        predictions = classifier.predict(X_test)
        probabilities = classifier.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, predictions)
        avg_confidence = np.mean(np.max(probabilities, axis=1))
        
        # Detailed classification report
        report = classification_report(test_labels, predictions, output_dict=True, zero_division=0)
        
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  Avg Confidence: {avg_confidence:.3f}")
        
        return {
            'accuracy': accuracy,
            'average_confidence': avg_confidence,
            'per_class_metrics': {intent: metrics for intent, metrics in report.items() if intent not in ['accuracy', 'macro avg', 'weighted avg']},
            'classification_report': report,
            'predictions': predictions.tolist(),
            'true_labels': test_labels,
            'probabilities': probabilities.tolist()
        }
        
    def run_final_tuning(self):
        """Run the complete final tuning optimization"""
        print("🚀 Starting Final Tuning Optimization...")
        
        # Load training data
        training_data, metadata = self.load_latest_training_data()
        
        # Create targeted balanced dataset
        balanced_data = self.create_targeted_balanced_dataset(training_data)
        
        # Prepare training data
        train_texts = [sample['text'] for sample in balanced_data]
        train_labels = [sample['intent'] for sample in balanced_data]
        
        # Extract enhanced features
        X_train, tfidf = self.extract_enhanced_features(train_texts)
        
        # Train ensemble classifier
        classifier = self.train_ensemble_classifier(X_train, train_labels)
        
        # Create test samples
        test_samples = self.create_test_samples()
        
        # Evaluate classifier
        results = self.evaluate_classifier(classifier, tfidf, test_samples)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = self.results_dir / f"final_tuning_results_{timestamp}.json"
        
        final_results = {
            'optimization_completed': datetime.now().isoformat(),
            'original_training_samples': len(training_data),
            'balanced_training_samples': len(balanced_data),
            'test_samples': len(test_samples),
            'feature_count': X_train.shape[1],
            'targeted_multipliers_used': True,
            'ensemble_method': 'VotingClassifier(RF+LR+SVM)',
            'results': results
        }
        
        with open(results_file, 'w') as f:
            json.dump(final_results, f, indent=2)
            
        # Save model
        model_file = self.results_dir / f"final_tuned_model_{timestamp}.pkl"
        with open(model_file, 'wb') as f:
            pickle.dump({
                'classifier': classifier,
                'tfidf': tfidf,
                'timestamp': timestamp
            }, f)
            
        print("✅ Final tuning optimization complete!")
        print(f"📁 Results saved to: {results_file}")
        print(f"🤖 Model saved to: {model_file}")
        
        print("\n=== Final Tuning Results ===")
        print(f"🎯 Final Accuracy: {results['accuracy']:.1%}")
        print(f"🔮 Average Confidence: {results['average_confidence']:.3f}")
        print(f"📊 Features Used: {X_train.shape[1]}")
        
        baseline_accuracy = 0.37  # Original baseline
        improvement = (results['accuracy'] - baseline_accuracy) * 100
        print(f"📈 Improvement over baseline: +{improvement:.1f}%")
        
        # Show top F1 scores
        f1_scores = [(intent, metrics['f1-score']) for intent, metrics in results['per_class_metrics'].items()]
        f1_scores.sort(key=lambda x: x[1], reverse=True)
        
        print("\n🏆 Top F1 scores:")
        for intent, f1 in f1_scores[:8]:
            support = results['per_class_metrics'][intent]['support']
            print(f"  {intent}: {f1:.3f} (support: {support})")
            
        target_accuracy = 0.80
        current_accuracy = results['accuracy']
        if current_accuracy >= target_accuracy:
            print(f"\n🎉 TARGET ACHIEVED! {current_accuracy:.1%} >= {target_accuracy:.1%}")
        else:
            gap = (target_accuracy - current_accuracy) * 100
            print(f"\n📊 Progress: {current_accuracy:.1%} / {target_accuracy:.1%} (need {gap:.1f}% more)")
            
        return results

if __name__ == "__main__":
    optimizer = FinalTuningOptimizer()
    results = optimizer.run_final_tuning()