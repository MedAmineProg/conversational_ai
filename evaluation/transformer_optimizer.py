import os
import sys
import json
import numpy as np
from typing import Dict, List, Any, Tuple
from collections import Counter, defaultdict
from datetime import datetime
import pickle
import time

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.nlu.optimized_transformer_classifier import OptimizedTransformerClassifier, compare_models
from evaluation.intent_mapper import IntentMapper
from evaluation.improved_classifiers import ImprovedRuleBasedClassifier

class TransformerOptimizer:
    """Comprehensive transformer optimization and training system"""
    
    def __init__(self):
        self.intent_mapper = IntentMapper()
        self.results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'evaluation_results')
        os.makedirs(self.results_dir, exist_ok=True)
        
        # MASSIVE to call assistant intent mapping
        self.massive_to_assistant_mapping = {
            'general_greet': 'greeting',
            'general_bye': 'greeting', 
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
    
    def load_massive_data(self, massive_file_path: str = None, max_samples_per_intent: int = 1000) -> Dict[str, Any]:
        """Load and process MASSIVE dataset for training"""
        if massive_file_path is None:
            massive_file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                           '1.0', 'data', 'en-US.jsonl')
        
        if not os.path.exists(massive_file_path):
            print(f"⚠️ MASSIVE dataset not found at: {massive_file_path}")
            return self._create_synthetic_training_data()
        
        print(f"📂 Loading MASSIVE dataset from: {massive_file_path}")
        
        training_samples = []
        validation_samples = []
        intent_counts = Counter()
        
        with open(massive_file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    
                    massive_intent = data.get('intent')
                    utterance = data.get('utt', '').strip()
                    partition = data.get('partition', 'train')
                    
                    # Skip empty utterances
                    if not utterance:
                        continue
                    
                    # Map MASSIVE intent to call assistant intent
                    assistant_intent = self.massive_to_assistant_mapping.get(massive_intent)
                    if not assistant_intent:
                        continue
                    
                    # Limit samples per intent to prevent imbalance
                    if intent_counts[assistant_intent] >= max_samples_per_intent:
                        continue
                    
                    sample = {
                        'text': utterance,
                        'intent': assistant_intent,
                        'source': f'MASSIVE_{massive_intent}',
                        'partition': partition
                    }
                    
                    if partition == 'train':
                        training_samples.append(sample)
                    elif partition in ['dev', 'test']:
                        validation_samples.append(sample)
                    
                    intent_counts[assistant_intent] += 1
                    
                except json.JSONDecodeError as e:
                    print(f"⚠️ Error parsing line {line_num}: {e}")
                    continue
        
        print(f"✅ Loaded {len(training_samples)} training and {len(validation_samples)} validation samples")
        print(f"📊 Intent distribution: {dict(intent_counts)}")
        
        return {
            'training_data': training_samples,
            'validation_data': validation_samples,
            'intent_counts': dict(intent_counts),
            'total_samples': len(training_samples) + len(validation_samples)
        }
    
    def _create_synthetic_training_data(self) -> Dict[str, Any]:
        """Create synthetic training data as fallback"""
        print("📝 Creating synthetic training data...")
        
        synthetic_data = {
            'greeting': [
                "Hello, how are you today?", "Hi there, good morning!", "Hey, what's up?",
                "Good afternoon, how can I help?", "Greetings, nice to meet you",
                "Goodbye, have a great day", "Bye, see you later", "Take care!"
            ],
            'message_taking': [
                "Can I leave a message for John?", "Please tell them I called",
                "I'd like to leave a message", "Can you take a message?",
                "Let them know I stopped by", "Record this message please"
            ],
            'information_request': [
                "What are your business hours?", "When are you open?",
                "How much does this cost?", "What's the price?",
                "Where are you located?", "What's your address?",
                "Can you give me directions?", "What services do you offer?"
            ],
            'general_inquiry': [
                "I have a question", "Can you help me?", "I need assistance",
                "Tell me about your company", "What can you do for me?",
                "I'm looking for information", "Can I speak to someone?"
            ],
            'technical_support': [
                "I have a technical problem", "Something is not working",
                "I need technical help", "There's an error", "It's broken",
                "I have a complaint", "This product is defective"
            ],
            'appointment_booking': [
                "I'd like to schedule an appointment", "Can I book a meeting?",
                "When are you available?", "I need to make an appointment",
                "Can we set up a time to meet?", "I want to reserve a slot"
            ]
        }
        
        training_samples = []
        for intent, examples in synthetic_data.items():
            for text in examples:
                training_samples.append({
                    'text': text,
                    'intent': intent,
                    'source': 'synthetic'
                })
        
        # Split into train/validation
        split_idx = int(0.8 * len(training_samples))
        
        return {
            'training_data': training_samples[:split_idx],
            'validation_data': training_samples[split_idx:],
            'intent_counts': {intent: len(examples) for intent, examples in synthetic_data.items()},
            'total_samples': len(training_samples)
        }
    
    def optimize_single_model(self, model_name: str, dataset: Dict[str, Any], 
                            fine_tune: bool = True, epochs: int = 3) -> Dict[str, Any]:
        """Optimize a single transformer model"""
        print(f"🔧 Optimizing {model_name}...")
        
        start_time = time.time()
        
        try:
            # Initialize classifier
            classifier = OptimizedTransformerClassifier(
                model_name=model_name,
                confidence_threshold=0.5  # Lower threshold for better recall
            )
            
            # Evaluate baseline performance
            print("📊 Evaluating baseline performance...")
            baseline_eval = classifier.evaluate(dataset['validation_data'])
            baseline_accuracy = baseline_eval.get('accuracy', 0.0)
            
            print(f"📈 Baseline accuracy: {baseline_accuracy:.3f}")
            
            # Fine-tune if requested and training data available
            fine_tuned_accuracy = baseline_accuracy
            if fine_tune and dataset['training_data']:
                print(f"🎯 Fine-tuning {model_name} for {epochs} epochs...")
                
                success = classifier.fine_tune(
                    training_data=dataset['training_data'],
                    validation_data=dataset['validation_data'],
                    epochs=epochs,
                    learning_rate=2e-5
                )
                
                if success:
                    # Evaluate fine-tuned performance
                    print("📊 Evaluating fine-tuned performance...")
                    fine_tuned_eval = classifier.evaluate(dataset['validation_data'])
                    fine_tuned_accuracy = fine_tuned_eval.get('accuracy', 0.0)
                    
                    print(f"📈 Fine-tuned accuracy: {fine_tuned_accuracy:.3f}")
                    print(f"📈 Improvement: {fine_tuned_accuracy - baseline_accuracy:.3f}")
                else:
                    print("⚠️ Fine-tuning failed, using baseline model")
            
            # Test inference speed
            print("⚡ Testing inference speed...")
            test_texts = [sample['text'] for sample in dataset['validation_data'][:100]]
            
            speed_start = time.time()
            batch_results = classifier.classify_batch(test_texts)
            speed_end = time.time()
            
            inference_time = (speed_end - speed_start) / len(test_texts)
            
            total_time = time.time() - start_time
            
            return {
                'model_name': model_name,
                'baseline_accuracy': baseline_accuracy,
                'fine_tuned_accuracy': fine_tuned_accuracy,
                'improvement': fine_tuned_accuracy - baseline_accuracy,
                'inference_time_per_sample': inference_time,
                'total_optimization_time': total_time,
                'fine_tuning_success': fine_tune and fine_tuned_accuracy > baseline_accuracy,
                'model_info': classifier.get_model_info()
            }
            
        except Exception as e:
            print(f"❌ Error optimizing {model_name}: {e}")
            return {
                'model_name': model_name,
                'error': str(e),
                'baseline_accuracy': 0.0,
                'fine_tuned_accuracy': 0.0
            }
    
    def compare_all_models(self, dataset: Dict[str, Any], fine_tune: bool = True) -> Dict[str, Any]:
        """Compare all available transformer models"""
        print("🏆 Comparing all transformer models...")
        
        models_to_test = [
            "distilbert-base-uncased",
            "roberta-base", 
            "microsoft/deberta-v3-base"
        ]
        
        results = {}
        
        for model_name in models_to_test:
            print(f"\n{'='*60}")
            print(f"Testing: {model_name}")
            print(f"{'='*60}")
            
            model_results = self.optimize_single_model(
                model_name=model_name,
                dataset=dataset,
                fine_tune=fine_tune,
                epochs=2  # Reduced epochs for comparison
            )
            
            results[model_name] = model_results
            
            if 'error' not in model_results:
                print(f"✅ {model_name}: {model_results['fine_tuned_accuracy']:.3f} accuracy")
            else:
                print(f"❌ {model_name}: Failed - {model_results['error']}")
        
        # Find best model
        best_model = None
        best_accuracy = 0.0
        
        for model_name, result in results.items():
            if 'error' not in result and result['fine_tuned_accuracy'] > best_accuracy:
                best_accuracy = result['fine_tuned_accuracy']
                best_model = model_name
        
        results['best_model'] = best_model
        results['best_accuracy'] = best_accuracy
        
        return results
    
    def create_ensemble_classifier(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """Create an ensemble of optimized transformer and rule-based classifier"""
        print("🤝 Creating ensemble classifier...")
        
        # Get best transformer model
        comparison_results = self.compare_all_models(dataset, fine_tune=True)
        best_transformer_name = comparison_results.get('best_model')
        
        if not best_transformer_name:
            print("❌ No successful transformer model found")
            return {'error': 'No successful transformer model'}
        
        print(f"🏆 Best transformer: {best_transformer_name}")
        
        # Initialize best transformer
        transformer_classifier = OptimizedTransformerClassifier(model_name=best_transformer_name)
        
        # Initialize rule-based classifier
        rule_classifier = ImprovedRuleBasedClassifier()
        
        # Test ensemble performance
        print("📊 Testing ensemble performance...")
        
        correct_predictions = 0
        total_predictions = 0
        
        for sample in dataset['validation_data']:
            text = sample['text']
            true_intent = sample['intent']
            
            # Get predictions from both classifiers
            transformer_intent, transformer_conf = transformer_classifier.classify_text(text)
            rule_intent, rule_conf = rule_classifier.classify_intent(text)
            
            # Ensemble logic: use transformer if high confidence, otherwise rule-based
            if transformer_conf > 0.7:
                final_intent = transformer_intent
            elif rule_conf > 0.6:
                final_intent = rule_intent
            else:
                # Use transformer as default
                final_intent = transformer_intent
            
            if final_intent == true_intent:
                correct_predictions += 1
            total_predictions += 1
        
        ensemble_accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
        
        print(f"🎯 Ensemble accuracy: {ensemble_accuracy:.3f}")
        
        return {
            'ensemble_accuracy': ensemble_accuracy,
            'best_transformer': best_transformer_name,
            'transformer_accuracy': comparison_results[best_transformer_name]['fine_tuned_accuracy'],
            'comparison_results': comparison_results
        }
    
    def save_optimization_results(self, results: Dict[str, Any], dataset_info: Dict[str, Any]) -> str:
        """Save optimization results to file"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        results_file = os.path.join(self.results_dir, f'transformer_optimization_results_{timestamp}.json')
        
        full_results = {
            'timestamp': timestamp,
            'dataset_info': dataset_info,
            'optimization_results': results,
            'summary': {
                'best_model': results.get('best_model'),
                'best_accuracy': results.get('best_accuracy', 0.0),
                'ensemble_accuracy': results.get('ensemble_accuracy', 0.0)
            }
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(full_results, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Results saved to: {results_file}")
        return results_file
    
    def run_complete_optimization(self) -> Dict[str, Any]:
        """Run the complete transformer optimization pipeline"""
        print("🚀 Starting Complete Transformer Optimization Pipeline")
        print("=" * 60)
        
        try:
            # Load dataset
            print("📂 Loading training dataset...")
            dataset = self.load_massive_data(max_samples_per_intent=500)  # Limit for faster training
            
            if not dataset['training_data']:
                print("❌ No training data available")
                return {'error': 'No training data'}
            
            # Run model comparison and optimization
            print("\n🔧 Starting model optimization...")
            optimization_results = self.compare_all_models(dataset, fine_tune=True)
            
            # Create ensemble
            print("\n🤝 Creating ensemble classifier...")
            ensemble_results = self.create_ensemble_classifier(dataset)
            
            # Combine results
            final_results = {
                **optimization_results,
                **ensemble_results
            }
            
            # Save results
            results_file = self.save_optimization_results(final_results, dataset)
            
            print("\n🎉 Transformer Optimization Completed Successfully!")
            print(f"📈 Best single model: {final_results.get('best_model')} ({final_results.get('best_accuracy', 0):.3f})")
            print(f"📈 Ensemble accuracy: {final_results.get('ensemble_accuracy', 0):.3f}")
            
            return {
                'success': True,
                'results_file': results_file,
                'results': final_results
            }
            
        except Exception as e:
            print(f"❌ Error in optimization pipeline: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }

def main():
    """Main function to run transformer optimization"""
    optimizer = TransformerOptimizer()
    results = optimizer.run_complete_optimization()
    
    if results['success']:
        print(f"\n✅ Optimization completed successfully!")
        print(f"📄 Results saved to: {results['results_file']}")
    else:
        print(f"\n❌ Optimization failed: {results['error']}")
        sys.exit(1)

if __name__ == "__main__":
    main()