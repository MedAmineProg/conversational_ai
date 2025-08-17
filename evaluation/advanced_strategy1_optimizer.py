#!/usr/bin/env python3
"""
Advanced Strategy 1 Optimizer - Simplified and Robust

Implements advanced optimizations including:
- Feature engineering (TF-IDF, n-grams, pattern features)
- Ensemble methods (Random Forest with optimized parameters)
- Advanced class balancing
"""

import os
import sys
import json
import numpy as np
from typing import Dict, List, Any, Tuple
from collections import Counter
from datetime import datetime
import pickle
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import re

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.intent_mapping_fix import IntentMappingFixer

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedStrategy1Optimizer:
    """Advanced optimizer for Strategy 1 with robust ML techniques."""
    
    def __init__(self):
        self.intent_fixer = IntentMappingFixer()
        
        # Advanced feature extractors
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            stop_words='english',
            lowercase=True,
            strip_accents='ascii',
            min_df=2,
            max_df=0.95
        )
        
        # Optimized class weights (simplified approach)
        self.class_weight_multipliers = {
            "general_inquiry": 1.2,
            "product_inquiry": 2.5,
            "other_request": 2.0,
            "complaint": 2.2,
            "speak_to_agent": 2.0,
            "greeting": 0.8,
            "goodbye": 0.8,
            "appointment": 2.0,
            "leave_message": 2.5,
            "thank_you": 0.6,
            "confirm": 1.5,
            "deny": 1.5,
            "pricing": 2.0,
            "location": 2.0,
            "ask_hours": 1.8
        }
    
    def extract_advanced_features(self, texts: List[str]) -> np.ndarray:
        """Extract advanced features from texts."""
        print("🔧 Extracting advanced features...")
        
        # 1. TF-IDF features
        tfidf_features = self.tfidf_vectorizer.fit_transform(texts)
        
        # 2. Length-based features
        length_features = np.array([
            [len(text), len(text.split()), text.count('?'), text.count('!')]
            for text in texts
        ])
        
        # 3. Pattern-based features
        pattern_features = []
        for text in texts:
            text_lower = text.lower()
            features_row = [
                1 if any(word in text_lower for word in ['hello', 'hi', 'hey', 'good morning', 'good afternoon']) else 0,
                1 if any(word in text_lower for word in ['bye', 'goodbye', 'see you', 'talk later', 'have a']) else 0,
                1 if any(word in text_lower for word in ['book', 'schedule', 'appointment', 'meeting', 'reserve']) else 0,
                1 if any(word in text_lower for word in ['complain', 'problem', 'issue', 'wrong', 'bad', 'terrible']) else 0,
                1 if any(word in text_lower for word in ['agent', 'human', 'person', 'speak', 'talk to', 'transfer']) else 0,
                1 if any(word in text_lower for word in ['emergency', 'urgent', 'help', 'asap', 'immediately']) else 0,
                1 if any(word in text_lower for word in ['price', 'cost', 'how much', 'expensive', 'cheap', 'fee']) else 0,
                1 if any(word in text_lower for word in ['where', 'location', 'address', 'directions', 'find you']) else 0,
                1 if any(word in text_lower for word in ['hours', 'open', 'close', 'when', 'time', 'available']) else 0,
                1 if any(word in text_lower for word in ['thank', 'thanks', 'appreciate', 'grateful']) else 0,
                1 if any(word in text_lower for word in ['yes', 'yeah', 'sure', 'okay', 'correct', 'right']) else 0,
                1 if any(word in text_lower for word in ['no', 'nope', 'wrong', 'incorrect', 'not']) else 0,
                1 if any(word in text_lower for word in ['message', 'leave', 'voicemail', 'call back']) else 0,
                1 if '?' in text else 0,
                1 if '!' in text else 0,
                len(re.findall(r'[A-Z]', text)),
                1 if len(text) > 50 else 0,  # Long text indicator
                text.count(' '),  # Word count approximation
            ]
            pattern_features.append(features_row)
        
        pattern_features = np.array(pattern_features)
        
        # 4. Combine all features
        combined_features = np.hstack([
            tfidf_features.toarray(),
            length_features,
            pattern_features
        ])
        
        print(f"✅ Extracted {combined_features.shape[1]} combined features")
        return combined_features
    
    def create_balanced_dataset(self, texts: List[str], labels: List[str]) -> Tuple[List[str], List[str]]:
        """Create a balanced dataset using class weight multipliers."""
        print("⚖️ Creating balanced dataset...")
        
        # Count class frequencies
        label_counts = Counter(labels)
        print(f"Original class distribution: {dict(label_counts)}")
        
        # Calculate target counts based on multipliers
        max_count = max(label_counts.values())
        balanced_texts = []
        balanced_labels = []
        
        for label in set(labels):
            label_texts = [text for text, lbl in zip(texts, labels) if lbl == label]
            multiplier = self.class_weight_multipliers.get(label, 1.0)
            
            # Calculate target count
            target_count = int(max_count * multiplier * 0.3)  # Scale down to prevent explosion
            target_count = max(target_count, len(label_texts))  # At least original count
            
            # Oversample by repeating examples
            current_texts = label_texts.copy()
            while len(current_texts) < target_count:
                current_texts.extend(label_texts[:min(len(label_texts), target_count - len(current_texts))])
            
            # Add to balanced dataset
            balanced_texts.extend(current_texts[:target_count])
            balanced_labels.extend([label] * target_count)
        
        # Shuffle the balanced dataset
        combined = list(zip(balanced_texts, balanced_labels))
        np.random.shuffle(combined)
        balanced_texts, balanced_labels = zip(*combined)
        
        new_label_counts = Counter(balanced_labels)
        print(f"Balanced class distribution: {dict(new_label_counts)}")
        print(f"Dataset size: {len(balanced_texts)} (was {len(texts)})")
        
        return list(balanced_texts), list(balanced_labels)
    
    def train_optimized_classifier(self, X_train: np.ndarray, y_train: List[str]) -> RandomForestClassifier:
        """Train an optimized Random Forest classifier."""
        print("🌲 Training optimized Random Forest classifier...")
        
        # Optimized hyperparameters based on common best practices
        classifier = RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            bootstrap=True,
            class_weight='balanced',  # Use sklearn's balanced weighting
            random_state=42,
            n_jobs=-1
        )
        
        classifier.fit(X_train, y_train)
        print("✅ Classifier training complete")
        
        return classifier
    
    def load_fixed_training_data(self) -> Dict[str, Any]:
        """Load the fixed training data."""
        results_dir = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results')
        fixed_files = [f for f in os.listdir(results_dir) 
                      if f.startswith('fixed_training_data_') and f.endswith('.json')]
        
        if not fixed_files:
            raise FileNotFoundError("No fixed training data found. Run intent_mapping_fix.py first.")
        
        # Get the most recent file
        fixed_files.sort(reverse=True)
        filepath = os.path.join(results_dir, fixed_files[0])
        
        print(f"📂 Loading fixed training data from: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        print(f"✅ Loaded {len(dataset['training_data'])} training samples")
        return dataset
    
    def load_benchmark_test_data(self) -> Tuple[List[str], List[str]]:
        """Load benchmark test data."""
        from evaluation.benchmark_intents import ESTABLISHED_INTENTS
        
        test_texts = []
        test_labels = []
        
        # Use more examples for better evaluation
        for intent, data in ESTABLISHED_INTENTS.items():
            examples = data.get('examples', [])
            # Use first 10 examples as test data
            for example in examples[:10]:
                test_texts.append(example)
                test_labels.append(intent)
        
        print(f"📊 Created {len(test_texts)} test samples from benchmark intents")
        return test_texts, test_labels
    
    def evaluate_classifier(self, classifier, X_test: np.ndarray, 
                          test_labels: List[str]) -> Dict[str, Any]:
        """Evaluate the classifier."""
        print("📊 Evaluating classifier...")
        
        # Make predictions
        predictions = classifier.predict(X_test)
        probabilities = classifier.predict_proba(X_test)
        
        # Map predictions back to benchmark intents
        mapped_predictions = []
        for pred in predictions:
            mapped_pred = self.intent_fixer.map_classifier_to_benchmark(pred)
            mapped_predictions.append(mapped_pred)
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, mapped_predictions)
        avg_confidence = np.mean(np.max(probabilities, axis=1))
        
        # Generate classification report
        class_report = classification_report(
            test_labels, mapped_predictions, 
            output_dict=True, zero_division=0
        )
        
        # Calculate per-class metrics manually for consistency
        per_class_metrics = {}
        unique_labels = sorted(set(test_labels + mapped_predictions))
        
        for label in unique_labels:
            tp = sum(1 for p, t in zip(mapped_predictions, test_labels) if p == label and t == label)
            fp = sum(1 for p, t in zip(mapped_predictions, test_labels) if p == label and t != label)
            fn = sum(1 for p, t in zip(mapped_predictions, test_labels) if p != label and t == label)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            support = sum(1 for t in test_labels if t == label)
            
            per_class_metrics[label] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': support
            }
        
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  Avg Confidence: {avg_confidence:.3f}")
        
        return {
            'accuracy': accuracy,
            'average_confidence': avg_confidence,
            'per_class_metrics': per_class_metrics,
            'classification_report': class_report,
            'predictions': mapped_predictions,
            'probabilities': probabilities.tolist()
        }
    
    def run_advanced_optimization(self) -> Dict[str, Any]:
        """Run the complete advanced optimization pipeline."""
        print("🚀 Starting Advanced Strategy 1 Optimization...")
        
        # Step 1: Load data
        dataset = self.load_fixed_training_data()
        training_data = dataset['training_data']
        
        # Step 2: Prepare data
        texts = [item['text'] for item in training_data]
        labels = [item['intent'] for item in training_data]
        
        # Step 3: Create balanced dataset
        balanced_texts, balanced_labels = self.create_balanced_dataset(texts, labels)
        
        # Step 4: Split data
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            balanced_texts, balanced_labels, test_size=0.2, random_state=42, stratify=balanced_labels
        )
        
        # Step 5: Extract features
        print("🔧 Extracting training features...")
        X_train = self.extract_advanced_features(train_texts)
        
        # Step 6: Train classifier
        classifier = self.train_optimized_classifier(X_train, train_labels)
        
        # Step 7: Prepare test data
        test_texts, test_labels = self.load_benchmark_test_data()
        
        # Extract test features using the same vectorizer
        print("🔧 Extracting test features...")
        test_tfidf = self.tfidf_vectorizer.transform(test_texts)
        
        # Extract other features for test data
        test_length_features = np.array([
            [len(text), len(text.split()), text.count('?'), text.count('!')]
            for text in test_texts
        ])
        
        test_pattern_features = []
        for text in test_texts:
            text_lower = text.lower()
            features_row = [
                1 if any(word in text_lower for word in ['hello', 'hi', 'hey', 'good morning', 'good afternoon']) else 0,
                1 if any(word in text_lower for word in ['bye', 'goodbye', 'see you', 'talk later', 'have a']) else 0,
                1 if any(word in text_lower for word in ['book', 'schedule', 'appointment', 'meeting', 'reserve']) else 0,
                1 if any(word in text_lower for word in ['complain', 'problem', 'issue', 'wrong', 'bad', 'terrible']) else 0,
                1 if any(word in text_lower for word in ['agent', 'human', 'person', 'speak', 'talk to', 'transfer']) else 0,
                1 if any(word in text_lower for word in ['emergency', 'urgent', 'help', 'asap', 'immediately']) else 0,
                1 if any(word in text_lower for word in ['price', 'cost', 'how much', 'expensive', 'cheap', 'fee']) else 0,
                1 if any(word in text_lower for word in ['where', 'location', 'address', 'directions', 'find you']) else 0,
                1 if any(word in text_lower for word in ['hours', 'open', 'close', 'when', 'time', 'available']) else 0,
                1 if any(word in text_lower for word in ['thank', 'thanks', 'appreciate', 'grateful']) else 0,
                1 if any(word in text_lower for word in ['yes', 'yeah', 'sure', 'okay', 'correct', 'right']) else 0,
                1 if any(word in text_lower for word in ['no', 'nope', 'wrong', 'incorrect', 'not']) else 0,
                1 if any(word in text_lower for word in ['message', 'leave', 'voicemail', 'call back']) else 0,
                1 if '?' in text else 0,
                1 if '!' in text else 0,
                len(re.findall(r'[A-Z]', text)),
                1 if len(text) > 50 else 0,
                text.count(' '),
            ]
            test_pattern_features.append(features_row)
        
        test_pattern_features = np.array(test_pattern_features)
        
        # Combine test features
        X_test = np.hstack([
            test_tfidf.toarray(),
            test_length_features,
            test_pattern_features
        ])
        
        # Step 8: Evaluate
        results = self.evaluate_classifier(classifier, X_test, test_labels)
        
        # Step 9: Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_dir = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results')
        os.makedirs(results_dir, exist_ok=True)
        
        results_data = {
            'optimization_completed': datetime.now().isoformat(),
            'original_training_samples': len(texts),
            'balanced_training_samples': len(train_texts),
            'validation_samples': len(val_texts),
            'test_samples': len(test_texts),
            'feature_count': X_train.shape[1],
            'class_weight_multipliers': self.class_weight_multipliers,
            'results': results
        }
        
        results_path = os.path.join(results_dir, f'advanced_strategy1_results_{timestamp}.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)
        
        # Save the trained model
        model_path = os.path.join(results_dir, f'advanced_model_{timestamp}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump({
                'classifier': classifier,
                'tfidf_vectorizer': self.tfidf_vectorizer,
                'intent_fixer': self.intent_fixer
            }, f)
        
        print(f"✅ Advanced optimization complete!")
        print(f"📁 Results saved to: {results_path}")
        print(f"🤖 Model saved to: {model_path}")
        
        return results_data

def main():
    """Main function to run advanced optimization."""
    optimizer = AdvancedStrategy1Optimizer()
    results = optimizer.run_advanced_optimization()
    
    # Print summary
    print("\n=== Advanced Optimization Results ===")
    accuracy = results['results']['accuracy']
    confidence = results['results']['average_confidence']
    
    print(f"🎯 Final Accuracy: {accuracy:.1%}")
    print(f"🔮 Average Confidence: {confidence:.3f}")
    print(f"📊 Features Used: {results['feature_count']}")
    
    # Show improvement
    baseline_accuracy = 0.54  # From previous fixed trainer
    improvement = (accuracy - baseline_accuracy) / baseline_accuracy * 100
    print(f"📈 Improvement over baseline: {improvement:+.1f}%")
    
    # Show top performing intents
    metrics = results['results']['per_class_metrics']
    sorted_intents = sorted(metrics.items(), key=lambda x: x[1]['f1'], reverse=True)
    print("\n🏆 Top F1 scores:")
    for intent, metric in sorted_intents[:8]:
        if metric['support'] > 0:
            print(f"  {intent}: {metric['f1']:.3f} (support: {metric['support']})")
    
    # Check if we reached target
    target_accuracy = 0.80
    if accuracy >= target_accuracy:
        print(f"\n🎉 TARGET ACHIEVED! Accuracy {accuracy:.1%} >= {target_accuracy:.1%}")
    else:
        remaining = target_accuracy - accuracy
        print(f"\n📊 Progress: {accuracy:.1%} / {target_accuracy:.1%} (need {remaining:.1%} more)")

if __name__ == "__main__":
    main()