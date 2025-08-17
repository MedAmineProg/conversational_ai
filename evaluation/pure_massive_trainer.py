import os
import sys
import json
import re
import numpy as np
from typing import Dict, List, Any, Tuple
from collections import Counter, defaultdict
from datetime import datetime
import pickle

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.intent_mapper import IntentMapper
from evaluation.improved_classifiers import ImprovedRuleBasedClassifier, HybridNLUClassifier
from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier

class PureMASSIVETrainer:
    """Trainer that uses only real MASSIVE dataset examples without any synthetic data"""
    
    def __init__(self):
        self.intent_mapper = IntentMapper()
        
        # Call assistant intent mapping for MASSIVE intents
        self.massive_to_assistant_mapping = {
            'general_greet': 'greeting',
            'general_bye': 'goodbye', 
            'general_quirky': 'general_inquiry',
            'qa_definition': 'information_request',
            'qa_factoid': 'information_request',
            'qa_maths': 'information_request',
            'qa_stock': 'information_request',
            'qa_currency': 'information_request',
            'recommendation_events': 'information_request',
            'recommendation_locations': 'information_request',
            'recommendation_movies': 'information_request',
            'email_query': 'message_taking',
            'email_sendemail': 'message_taking',
            'calendar_query': 'appointment_booking',
            'calendar_set': 'appointment_booking',
            'calendar_remove': 'appointment_booking',
            'takeaway_order': 'appointment_booking',
            'takeaway_query': 'information_request',
            'transport_query': 'information_request',
            'transport_ticket': 'appointment_booking',
            'transport_taxi': 'appointment_booking',
            'weather_query': 'information_request',
            'news_query': 'information_request',
            'alarm_set': 'appointment_booking',
            'alarm_query': 'information_request',
            'alarm_remove': 'appointment_booking',
            'timer_set': 'appointment_booking',
            'timer_query': 'information_request',
            'timer_remove': 'appointment_booking',
            'datetime_query': 'information_request',
            'datetime_convert': 'information_request',
            'lists_createoradd': 'message_taking',
            'lists_query': 'information_request',
            'lists_remove': 'message_taking',
            'music_query': 'information_request',
            'music_settings': 'technical_support',
            'play_music': 'information_request',
            'play_podcasts': 'information_request',
            'play_audiobook': 'information_request',
            'play_radio': 'information_request',
            'play_game': 'information_request',
            'audio_volume_up': 'technical_support',
            'audio_volume_down': 'technical_support',
            'audio_volume_mute': 'technical_support',
            'audio_volume_other': 'technical_support',
            'social_query': 'information_request',
            'social_post': 'message_taking',
            'cooking_query': 'information_request',
            'cooking_recipe': 'information_request',
            'iot_hue_lightchange': 'technical_support',
            'iot_hue_lighton': 'technical_support',
            'iot_hue_lightoff': 'technical_support',
            'iot_hue_lightdim': 'technical_support',
            'iot_wemo_on': 'technical_support',
            'iot_wemo_off': 'technical_support',
            'iot_cleaning': 'technical_support',
            'iot_coffee': 'technical_support'
        }
    
    def load_massive_data(self, massive_file_path: str = None) -> Dict[str, Any]:
        """Load and process real MASSIVE dataset"""
        if massive_file_path is None:
            massive_file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                           '1.0', 'data', 'en-US.jsonl')
        
        if not os.path.exists(massive_file_path):
            raise FileNotFoundError(f"MASSIVE dataset not found at: {massive_file_path}")
        
        print(f"📂 Loading real MASSIVE dataset from: {massive_file_path}")
        
        training_samples = []
        intent_counts = Counter()
        
        with open(massive_file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    
                    # Only use training partition
                    if data.get('partition') != 'train':
                        continue
                    
                    massive_intent = data.get('intent')
                    utterance = data.get('utt', '').strip()
                    
                    # Skip empty utterances
                    if not utterance:
                        continue
                    
                    # Map MASSIVE intent to call assistant intent
                    assistant_intent = self.massive_to_assistant_mapping.get(massive_intent)
                    if assistant_intent:
                        training_samples.append({
                            'text': utterance,
                            'intent': assistant_intent,
                            'entities': [],
                            'confidence': 0.95,  # High confidence for real data
                            'source': 'massive_real',
                            'original_intent': massive_intent,
                            'massive_id': data.get('id')
                        })
                        intent_counts[assistant_intent] += 1
                
                except json.JSONDecodeError as e:
                    print(f"⚠️ Warning: Could not parse line {line_num}: {e}")
                    continue
        
        print(f"✅ Loaded {len(training_samples)} real MASSIVE training samples")
        print(f"📊 Intent distribution: {dict(intent_counts)}")
        
        return {
            'training_data': training_samples,
            'metadata': {
                'total_examples': len(training_samples),
                'source': 'massive_real',
                'class_distribution': dict(intent_counts),
                'intents': list(intent_counts.keys()),
                'created_at': datetime.now().isoformat()
            }
        }
    
    def calculate_class_weights(self, dataset: Dict[str, Any]) -> Dict[str, float]:
        """Calculate class weights for imbalanced dataset"""
        training_samples = dataset['training_data']
        intent_counts = Counter(sample['intent'] for sample in training_samples)
        
        total_samples = len(training_samples)
        num_classes = len(intent_counts)
        
        # Calculate balanced class weights
        class_weights = {}
        for intent, count in intent_counts.items():
            class_weights[intent] = total_samples / (num_classes * count)
        
        print(f"📊 Class weights: {class_weights}")
        return class_weights
    
    def prepare_training_data(self, dataset: Dict[str, Any]) -> Tuple[List[str], List[str], Dict[str, float]]:
        """Prepare training data for model training"""
        training_samples = dataset['training_data']
        
        texts = [sample['text'] for sample in training_samples]
        labels = [sample['intent'] for sample in training_samples]
        class_weights = self.calculate_class_weights(dataset)
        
        print(f"📝 Prepared {len(texts)} training samples across {len(set(labels))} intents")
        return texts, labels, class_weights
    
    def train_improved_rule_based_classifier(self, texts: List[str], labels: List[str], 
                                           class_weights: Dict[str, float]) -> ImprovedRuleBasedClassifier:
        """Train improved rule-based classifier"""
        print("🔧 Training improved rule-based classifier...")
        
        classifier = ImprovedRuleBasedClassifier()
        
        # Build weighted keyword patterns
        intent_keywords = defaultdict(list)
        for text, intent in zip(texts, labels):
            # Extract meaningful keywords (simple approach)
            words = text.lower().split()
            # Filter out common stop words
            stop_words = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours', 
                         'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 
                         'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 
                         'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are', 
                         'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 
                         'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 
                         'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 'after', 
                         'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 
                         'further', 'then', 'once'}
            
            keywords = [word for word in words if word not in stop_words and len(word) > 2]
            intent_keywords[intent].extend(keywords)
        
        # Build patterns with class weights by updating existing patterns
        for intent, keywords in intent_keywords.items():
            keyword_counts = Counter(keywords)
            weight = class_weights.get(intent, 1.0)
            
            # Get top keywords for this intent
            top_keywords = [kw for kw, count in keyword_counts.most_common(10)]
            
            # Update existing patterns if intent exists in classifier
            if intent in classifier.compiled_patterns:
                # Enhance existing patterns with learned keywords
                existing_weight = classifier.compiled_patterns[intent]['weight']
                classifier.compiled_patterns[intent]['weight'] = existing_weight * weight
                
                # Add new keywords to secondary patterns (simplified approach)
                new_secondary_pattern = '|'.join(re.escape(kw) for kw in top_keywords[:5])
                if new_secondary_pattern:
                    current_pattern = classifier.compiled_patterns[intent]['secondary'].pattern
                    enhanced_pattern = f"({current_pattern}|{new_secondary_pattern})"
                    classifier.compiled_patterns[intent]['secondary'] = re.compile(enhanced_pattern, re.IGNORECASE)
        
        print(f"✅ Enhanced rule-based classifier with {len(intent_keywords)} intent patterns")
        return classifier
    
    def train_enhanced_nlu_classifier(self, texts: List[str], labels: List[str], 
                                    class_weights: Dict[str, float]) -> EnhancedIntentClassifier:
        """Initialize enhanced NLU classifier (pre-trained)"""
        print("🧠 Initializing enhanced NLU classifier...")
        
        classifier = EnhancedIntentClassifier()
        
        # Enhanced NLU is pre-trained, so we just initialize it
        # The model is already trained and ready to use
        print("✅ Enhanced NLU classifier initialized (pre-trained model)")
        return classifier
    
    def evaluate_classifiers(self, classifiers: Dict[str, Any], 
                           test_texts: List[str], test_labels: List[str]) -> Dict[str, Any]:
        """Evaluate trained classifiers"""
        print("📊 Evaluating trained classifiers...")
        
        results = {}
        
        for name, classifier in classifiers.items():
            print(f"🔍 Evaluating {name}...")
            
            predictions = []
            confidences = []
            
            # Use true batch processing for enhanced NLU classifier to avoid GPU warnings
            if hasattr(classifier, 'classify_batch') and name == 'enhanced_nlu':
                try:
                    # Use the new batch processing method that processes all texts simultaneously
                    batch_results = classifier.classify_batch(test_texts)
                    for intent, entities, confidence in batch_results:
                        predictions.append(intent)
                        confidences.append(confidence)
                except Exception as e:
                    print(f"⚠️ Error in batch processing for {name}: {e}")
                    # Fallback to individual processing
                    for text in test_texts:
                        try:
                            intent, entities, confidence = classifier.classify_intent_and_extract_entities(text)
                            predictions.append(intent)
                            confidences.append(confidence)
                        except Exception as e2:
                            predictions.append('unknown')
                            confidences.append(0.0)
            else:
                # Standard processing for other classifiers
                for text in test_texts:
                    try:
                        if hasattr(classifier, 'classify_intent_and_extract_entities'):
                            # Enhanced NLU classifier (fallback)
                            intent, entities, confidence = classifier.classify_intent_and_extract_entities(text)
                            predictions.append(intent)
                            confidences.append(confidence)
                        elif hasattr(classifier, 'classify_intent'):
                            # Rule-based classifier
                            result = classifier.classify_intent(text)
                            if isinstance(result, dict):
                                predictions.append(result.get('intent', 'unknown'))
                                confidences.append(result.get('confidence', 0.0))
                            else:
                                predictions.append(result)
                                confidences.append(0.5)
                        elif hasattr(classifier, 'classify'):
                            # Generic classify method
                            result = classifier.classify(text)
                            if isinstance(result, dict):
                                predictions.append(result.get('intent', 'unknown'))
                                confidences.append(result.get('confidence', 0.0))
                            else:
                                predictions.append(result)
                                confidences.append(0.5)
                        else:
                            predictions.append('unknown')
                            confidences.append(0.0)
                    except Exception as e:
                        print(f"⚠️ Error classifying text with {name}: {e}")
                        predictions.append('unknown')
                        confidences.append(0.0)
            
            # Calculate accuracy
            correct = sum(1 for pred, true in zip(predictions, test_labels) if pred == true)
            accuracy = correct / len(test_labels) if test_labels else 0.0
            
            results[name] = {
                'accuracy': accuracy,
                'predictions': predictions,
                'confidences': confidences,
                'avg_confidence': np.mean(confidences) if confidences else 0.0
            }
            
            print(f"✅ {name}: Accuracy = {accuracy:.3f}, Avg Confidence = {np.mean(confidences):.3f}")
        
        return results
    
    def save_models_and_results(self, classifiers: Dict[str, Any], results: Dict[str, Any], 
                              dataset_info: Dict[str, Any]) -> str:
        """Save trained models and results"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save models
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'production_model')
        os.makedirs(models_dir, exist_ok=True)
        
        models_file = os.path.join(models_dir, f'pure_massive_models_{timestamp}.pkl')
        with open(models_file, 'wb') as f:
            pickle.dump(classifiers, f)
        
        # Save results
        results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'evaluation_results')
        os.makedirs(results_dir, exist_ok=True)
        
        results_file = os.path.join(results_dir, f'pure_massive_training_results_{timestamp}.json')
        
        full_results = {
            'timestamp': timestamp,
            'dataset_info': dataset_info,
            'training_results': results,
            'models_saved_to': models_file
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(full_results, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Models saved to: {models_file}")
        print(f"📄 Results saved to: {results_file}")
        
        return results_file
    
    def run_complete_training_pipeline(self) -> Dict[str, Any]:
        """Run the complete training pipeline with real MASSIVE data"""
        print("🚀 Starting Pure MASSIVE Training Pipeline")
        print("=" * 50)
        
        try:
            # Load real MASSIVE dataset
            dataset = self.load_massive_data()
            
            # Prepare training data
            texts, labels, class_weights = self.prepare_training_data(dataset)
            
            # Split data for training and validation
            split_idx = int(0.8 * len(texts))
            train_texts, val_texts = texts[:split_idx], texts[split_idx:]
            train_labels, val_labels = labels[:split_idx], labels[split_idx:]
            
            print(f"📊 Training samples: {len(train_texts)}, Validation samples: {len(val_texts)}")
            
            # Train classifiers
            classifiers = {}
            
            # Train improved rule-based classifier
            classifiers['improved_rule_based'] = self.train_improved_rule_based_classifier(
                train_texts, train_labels, class_weights
            )
            
            # Train enhanced NLU classifier
            classifiers['enhanced_nlu'] = self.train_enhanced_nlu_classifier(
                train_texts, train_labels, class_weights
            )
            
            # Evaluate classifiers
            results = self.evaluate_classifiers(classifiers, val_texts, val_labels)
            
            # Save models and results
            results_file = self.save_models_and_results(classifiers, results, dataset['metadata'])
            
            print("\n🎉 Pure MASSIVE Training Pipeline Completed Successfully!")
            print(f"📈 Best accuracy: {max(r['accuracy'] for r in results.values()):.3f}")
            
            return {
                'success': True,
                'results_file': results_file,
                'classifiers': classifiers,
                'results': results,
                'dataset_info': dataset['metadata']
            }
            
        except Exception as e:
            print(f"❌ Error in training pipeline: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }

def main():
    """Main function to run the pure MASSIVE training pipeline"""
    trainer = PureMASSIVETrainer()
    results = trainer.run_complete_training_pipeline()
    
    if results['success']:
        print(f"\n✅ Training completed successfully!")
        print(f"📄 Results saved to: {results['results_file']}")
    else:
        print(f"\n❌ Training failed: {results['error']}")
        sys.exit(1)

if __name__ == "__main__":
    main()