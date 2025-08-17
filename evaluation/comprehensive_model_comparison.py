#!/usr/bin/env python3
"""
Comprehensive Model Comparison
Compares all available models: rule-based, original transformer, fine-tuned transformers, and ensemble.
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, List, Tuple, Any

import torch
from transformers import pipeline
import sys
sys.path.append('.')
sys.path.append('server')
sys.path.append('evaluation')

from improved_classifiers import ImprovedRuleBasedClassifier
from server.nlu.optimized_transformer_classifier import OptimizedTransformerClassifier

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ComprehensiveModelComparison:
    """Comprehensive comparison of all available models."""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Enhanced test samples for comprehensive evaluation
        self.test_samples = [
            # Transfer requests
            {"text": "I need to transfer my call to someone else", "intent": "transfer_request"},
            {"text": "Please connect me to billing department", "intent": "transfer_request"},
            {"text": "Transfer me to technical support", "intent": "transfer_request"},
            {"text": "Can you route me to sales?", "intent": "transfer_request"},
            {"text": "Put me through to a manager", "intent": "transfer_request"},
            
            # Message taking
            {"text": "Can you take a message for John?", "intent": "message_taking"},
            {"text": "Tell Sarah that Mike called", "intent": "message_taking"},
            {"text": "Please leave a note for the manager", "intent": "message_taking"},
            {"text": "Can you inform him I stopped by?", "intent": "message_taking"},
            {"text": "Let them know I'll call back later", "intent": "message_taking"},
            
            # Greetings
            {"text": "Hello, good morning", "intent": "greeting"},
            {"text": "Hi there, how are you?", "intent": "greeting"},
            {"text": "Good afternoon", "intent": "greeting"},
            {"text": "Hey there", "intent": "greeting"},
            {"text": "Greetings", "intent": "greeting"},
            
            # Agent availability
            {"text": "Is there an agent available to help me?", "intent": "agent_availability"},
            {"text": "Is anyone there to help?", "intent": "agent_availability"},
            {"text": "Can someone assist me?", "intent": "agent_availability"},
            {"text": "Are you open right now?", "intent": "agent_availability"},
            {"text": "Is customer service available?", "intent": "agent_availability"},
            
            # Emergency
            {"text": "This is an emergency, I need immediate help", "intent": "emergency"},
            {"text": "URGENT: System is down!", "intent": "emergency"},
            {"text": "Emergency situation here", "intent": "emergency"},
            {"text": "I need help immediately", "intent": "emergency"},
            {"text": "Critical issue - please help", "intent": "emergency"},
            
            # Technical support
            {"text": "I'm having technical issues with my account", "intent": "technical_support"},
            {"text": "My password isn't working", "intent": "technical_support"},
            {"text": "The website won't load", "intent": "technical_support"},
            {"text": "I can't log into my account", "intent": "technical_support"},
            {"text": "There's a bug in the system", "intent": "technical_support"},
            
            # Appointment booking
            {"text": "I'd like to book an appointment", "intent": "appointment_booking"},
            {"text": "Schedule a meeting for tomorrow", "intent": "appointment_booking"},
            {"text": "Can I make an appointment?", "intent": "appointment_booking"},
            {"text": "Book me a consultation", "intent": "appointment_booking"},
            {"text": "I want to schedule a call", "intent": "appointment_booking"},
            
            # Complaints
            {"text": "I want to file a complaint", "intent": "complaint"},
            {"text": "This service is terrible", "intent": "complaint"},
            {"text": "I'm very disappointed", "intent": "complaint"},
            {"text": "This is unacceptable", "intent": "complaint"},
            {"text": "I demand a refund", "intent": "complaint"},
            
            # Goodbye
            {"text": "Thank you, goodbye", "intent": "goodbye"},
            {"text": "Have a great day", "intent": "goodbye"},
            {"text": "Thanks for your help", "intent": "goodbye"},
            {"text": "See you later", "intent": "goodbye"},
            {"text": "Take care", "intent": "goodbye"},
            
            # Information requests
            {"text": "Can you give me information about your services?", "intent": "information_request"},
            {"text": "What are your business hours?", "intent": "information_request"},
            {"text": "Tell me about your products", "intent": "information_request"},
            {"text": "How much does this cost?", "intent": "information_request"},
            {"text": "What's included in the package?", "intent": "information_request"}
        ]
    
    def test_rule_based_classifier(self) -> Dict:
        """Test the improved rule-based classifier."""
        logger.info("Testing Rule-Based Classifier...")
        
        try:
            classifier = ImprovedRuleBasedClassifier()
            
            correct = 0
            total = len(self.test_samples)
            predictions = []
            inference_times = []
            
            for sample in self.test_samples:
                start_time = time.time()
                predicted_intent, confidence = classifier.classify_intent_simple(sample['text'])
                inference_time = (time.time() - start_time) * 1000  # Convert to ms
                
                inference_times.append(inference_time)
                is_correct = predicted_intent == sample['intent']
                if is_correct:
                    correct += 1
                
                predictions.append({
                    'text': sample['text'],
                    'expected': sample['intent'],
                    'predicted': predicted_intent,
                    'confidence': confidence,
                    'correct': is_correct,
                    'inference_time_ms': inference_time
                })
            
            accuracy = correct / total
            avg_inference_time = sum(inference_times) / len(inference_times)
            
            return {
                'model_name': 'rule_based',
                'accuracy': accuracy,
                'correct_predictions': correct,
                'total_predictions': total,
                'avg_inference_time_ms': avg_inference_time,
                'predictions': predictions,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error testing rule-based classifier: {e}")
            return {
                'model_name': 'rule_based',
                'error': str(e),
                'status': 'failed'
            }
    
    def test_original_transformer(self) -> Dict:
        """Test the original transformer classifier."""
        logger.info("Testing Original Transformer Classifier...")
        
        try:
            classifier = OptimizedTransformerClassifier()
            
            correct = 0
            total = len(self.test_samples)
            predictions = []
            inference_times = []
            
            for sample in self.test_samples:
                start_time = time.time()
                predicted_intent, confidence = classifier.classify_text(sample['text'])
                inference_time = (time.time() - start_time) * 1000  # Convert to ms
                
                inference_times.append(inference_time)
                is_correct = predicted_intent == sample['intent']
                if is_correct:
                    correct += 1
                
                predictions.append({
                    'text': sample['text'],
                    'expected': sample['intent'],
                    'predicted': predicted_intent,
                    'confidence': confidence,
                    'correct': is_correct,
                    'inference_time_ms': inference_time
                })
            
            accuracy = correct / total
            avg_inference_time = sum(inference_times) / len(inference_times)
            
            return {
                'model_name': 'original_transformer',
                'accuracy': accuracy,
                'correct_predictions': correct,
                'total_predictions': total,
                'avg_inference_time_ms': avg_inference_time,
                'predictions': predictions,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error testing original transformer: {e}")
            return {
                'model_name': 'original_transformer',
                'error': str(e),
                'status': 'failed'
            }
    
    def test_fine_tuned_model(self, model_path: str, model_name: str) -> Dict:
        """Test a fine-tuned transformer model."""
        logger.info(f"Testing Fine-tuned Model: {model_name}...")
        
        try:
            # Create pipeline for the fine-tuned model
            classifier = pipeline(
                "text-classification",
                model=model_path,
                tokenizer=model_path,
                device=0 if torch.cuda.is_available() else -1
            )
            
            # Intent mapping
            intent_labels = [
                'transfer_request', 'message_taking', 'greeting', 'agent_availability',
                'emergency', 'technical_support', 'appointment_booking', 'complaint',
                'goodbye', 'information_request'
            ]
            id_to_label = {i: label for i, label in enumerate(intent_labels)}
            
            correct = 0
            total = len(self.test_samples)
            predictions = []
            inference_times = []
            
            for sample in self.test_samples:
                start_time = time.time()
                result = classifier(sample['text'])
                inference_time = (time.time() - start_time) * 1000  # Convert to ms
                
                predicted_label = result[0]['label']
                confidence = result[0]['score']
                
                # Convert LABEL_X back to intent name
                if predicted_label.startswith('LABEL_'):
                    label_id = int(predicted_label.split('_')[1])
                    predicted_intent = id_to_label.get(label_id, 'unknown')
                else:
                    predicted_intent = predicted_label
                
                inference_times.append(inference_time)
                is_correct = predicted_intent == sample['intent']
                if is_correct:
                    correct += 1
                
                predictions.append({
                    'text': sample['text'],
                    'expected': sample['intent'],
                    'predicted': predicted_intent,
                    'confidence': confidence,
                    'correct': is_correct,
                    'inference_time_ms': inference_time
                })
            
            accuracy = correct / total
            avg_inference_time = sum(inference_times) / len(inference_times)
            
            return {
                'model_name': model_name,
                'model_path': model_path,
                'accuracy': accuracy,
                'correct_predictions': correct,
                'total_predictions': total,
                'avg_inference_time_ms': avg_inference_time,
                'predictions': predictions,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error testing fine-tuned model {model_name}: {e}")
            return {
                'model_name': model_name,
                'model_path': model_path,
                'error': str(e),
                'status': 'failed'
            }
    
    def test_ensemble_approach(self, rule_based_results: Dict, best_transformer_results: Dict) -> Dict:
        """Test ensemble approach combining rule-based and best transformer."""
        logger.info("Testing Ensemble Approach...")
        
        try:
            rule_classifier = ImprovedRuleBasedClassifier()
            
            # Use the best performing transformer
            if best_transformer_results['status'] == 'success':
                if 'model_path' in best_transformer_results:
                    # Fine-tuned model
                    transformer_classifier = pipeline(
                        "text-classification",
                        model=best_transformer_results['model_path'],
                        tokenizer=best_transformer_results['model_path'],
                        device=0 if torch.cuda.is_available() else -1
                    )
                    use_fine_tuned = True
                else:
                    # Original transformer
                    transformer_classifier = OptimizedTransformerClassifier()
                    use_fine_tuned = False
            else:
                # Fallback to original transformer
                transformer_classifier = OptimizedTransformerClassifier()
                use_fine_tuned = False
            
            correct = 0
            total = len(self.test_samples)
            predictions = []
            inference_times = []
            method_usage = {'rule_based': 0, 'transformer': 0}
            
            # Intent mapping for fine-tuned models
            intent_labels = [
                'transfer_request', 'message_taking', 'greeting', 'agent_availability',
                'emergency', 'technical_support', 'appointment_booking', 'complaint',
                'goodbye', 'information_request'
            ]
            id_to_label = {i: label for i, label in enumerate(intent_labels)}
            
            for sample in self.test_samples:
                start_time = time.time()
                
                # Get rule-based prediction
                rule_intent, rule_conf = rule_classifier.classify_intent_simple(sample['text'])
                
                # Get transformer prediction
                if use_fine_tuned:
                    trans_result = transformer_classifier(sample['text'])
                    trans_label = trans_result[0]['label']
                    trans_conf = trans_result[0]['score']
                    
                    # Convert LABEL_X back to intent name
                    if trans_label.startswith('LABEL_'):
                        label_id = int(trans_label.split('_')[1])
                        trans_intent = id_to_label.get(label_id, 'unknown')
                    else:
                        trans_intent = trans_label
                else:
                    trans_intent, trans_conf = transformer_classifier.classify_text(sample['text'])
                
                # Ensemble decision: Use rule-based if confidence > 0.7, otherwise transformer
                if rule_conf > 0.7:
                    final_intent = rule_intent
                    final_conf = rule_conf
                    method_used = 'rule_based'
                    method_usage['rule_based'] += 1
                else:
                    final_intent = trans_intent
                    final_conf = trans_conf
                    method_used = 'transformer'
                    method_usage['transformer'] += 1
                
                inference_time = (time.time() - start_time) * 1000  # Convert to ms
                inference_times.append(inference_time)
                
                is_correct = final_intent == sample['intent']
                if is_correct:
                    correct += 1
                
                predictions.append({
                    'text': sample['text'],
                    'expected': sample['intent'],
                    'predicted': final_intent,
                    'confidence': final_conf,
                    'method_used': method_used,
                    'rule_prediction': rule_intent,
                    'rule_confidence': rule_conf,
                    'transformer_prediction': trans_intent,
                    'transformer_confidence': trans_conf,
                    'correct': is_correct,
                    'inference_time_ms': inference_time
                })
            
            accuracy = correct / total
            avg_inference_time = sum(inference_times) / len(inference_times)
            
            return {
                'model_name': 'ensemble',
                'accuracy': accuracy,
                'correct_predictions': correct,
                'total_predictions': total,
                'avg_inference_time_ms': avg_inference_time,
                'method_usage': method_usage,
                'predictions': predictions,
                'status': 'success'
            }
            
        except Exception as e:
            logger.error(f"Error testing ensemble approach: {e}")
            return {
                'model_name': 'ensemble',
                'error': str(e),
                'status': 'failed'
            }
    
    def run_comprehensive_comparison(self) -> Dict:
        """Run comprehensive comparison of all models."""
        logger.info("\n🔍 Starting Comprehensive Model Comparison")
        logger.info("="*60)
        
        results = {
            'comparison_timestamp': datetime.now().isoformat(),
            'test_samples_count': len(self.test_samples),
            'models': {},
            'summary': {}
        }
        
        # Test rule-based classifier
        rule_results = self.test_rule_based_classifier()
        results['models']['rule_based'] = rule_results
        
        # Test original transformer
        original_transformer_results = self.test_original_transformer()
        results['models']['original_transformer'] = original_transformer_results
        
        # Test fine-tuned models
        fine_tuned_models = [
            ('fine_tuned_distilbert-base-uncased', './fine_tuned_distilbert-base-uncased'),
            ('fine_tuned_roberta-base', './fine_tuned_roberta-base')
        ]
        
        best_transformer_results = original_transformer_results
        best_accuracy = original_transformer_results.get('accuracy', 0)
        
        for model_name, model_path in fine_tuned_models:
            if os.path.exists(model_path):
                fine_tuned_results = self.test_fine_tuned_model(model_path, model_name)
                results['models'][model_name] = fine_tuned_results
                
                # Track best transformer
                if fine_tuned_results.get('accuracy', 0) > best_accuracy:
                    best_transformer_results = fine_tuned_results
                    best_accuracy = fine_tuned_results['accuracy']
            else:
                logger.warning(f"Fine-tuned model not found: {model_path}")
        
        # Test ensemble approach
        ensemble_results = self.test_ensemble_approach(rule_results, best_transformer_results)
        results['models']['ensemble'] = ensemble_results
        
        # Generate summary
        summary = {}
        best_overall_accuracy = 0
        best_overall_model = None
        
        for model_name, model_results in results['models'].items():
            if model_results.get('status') == 'success':
                accuracy = model_results['accuracy']
                summary[model_name] = {
                    'accuracy': accuracy,
                    'avg_inference_time_ms': model_results['avg_inference_time_ms']
                }
                
                if accuracy > best_overall_accuracy:
                    best_overall_accuracy = accuracy
                    best_overall_model = model_name
        
        results['summary'] = {
            'best_model': best_overall_model,
            'best_accuracy': best_overall_accuracy,
            'model_rankings': summary
        }
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = f"evaluation_results/comprehensive_model_comparison_{timestamp}.json"
        os.makedirs("evaluation_results", exist_ok=True)
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Print summary
        logger.info(f"\n📊 COMPREHENSIVE COMPARISON SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"Test samples: {len(self.test_samples)}")
        logger.info(f"Best model: {best_overall_model}")
        logger.info(f"Best accuracy: {best_overall_accuracy:.3f}")
        logger.info(f"\nModel Rankings:")
        
        for model_name, stats in sorted(summary.items(), key=lambda x: x[1]['accuracy'], reverse=True):
            logger.info(f"  {model_name}: {stats['accuracy']:.3f} accuracy, {stats['avg_inference_time_ms']:.1f}ms avg")
        
        logger.info(f"\nResults saved to: {results_path}")
        
        return results

def main():
    """Main function to run comprehensive model comparison."""
    comparator = ComprehensiveModelComparison()
    results = comparator.run_comprehensive_comparison()
    
    print("\n🎯 Comprehensive Model Comparison Complete!")
    if results['summary']['best_model']:
        print(f"Best model: {results['summary']['best_model']} with {results['summary']['best_accuracy']:.3f} accuracy")
    else:
        print("No models were successfully tested.")

if __name__ == "__main__":
    main()