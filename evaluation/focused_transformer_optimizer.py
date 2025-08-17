#!/usr/bin/env python3
"""
Focused Transformer Optimizer
Optimizes transformer models specifically for call assistant intent classification.
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, List, Tuple, Any

import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, pipeline
)
from datasets import Dataset
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FocusedTransformerOptimizer:
    """Focused optimizer for transformer models with domain-specific fine-tuning."""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Intent mapping for our domain
        self.intent_labels = [
            'transfer_request', 'message_taking', 'greeting', 'agent_availability',
            'emergency', 'technical_support', 'appointment_booking', 'complaint',
            'goodbye', 'information_request'
        ]
        self.label_to_id = {label: i for i, label in enumerate(self.intent_labels)}
        self.id_to_label = {i: label for i, label in enumerate(self.intent_labels)}
        
        # Test samples for quick evaluation
        self.test_samples = [
            {"text": "I need to transfer my call to someone else", "intent": "transfer_request"},
            {"text": "Can you take a message for John?", "intent": "message_taking"},
            {"text": "Hello, good morning", "intent": "greeting"},
            {"text": "Is there an agent available to help me?", "intent": "agent_availability"},
            {"text": "This is an emergency, I need immediate help", "intent": "emergency"},
            {"text": "I'm having technical issues with my account", "intent": "technical_support"},
            {"text": "I'd like to book an appointment", "intent": "appointment_booking"},
            {"text": "I want to file a complaint", "intent": "complaint"},
            {"text": "Thank you, goodbye", "intent": "goodbye"},
            {"text": "Can you give me information about your services?", "intent": "information_request"},
            {"text": "Please connect me to billing department", "intent": "transfer_request"},
            {"text": "Tell Sarah that Mike called", "intent": "message_taking"},
            {"text": "Hi there, how are you?", "intent": "greeting"},
            {"text": "Is anyone there to help?", "intent": "agent_availability"},
            {"text": "URGENT: System is down!", "intent": "emergency"}
        ]
    
    def load_training_data(self) -> List[Dict]:
        """Load training data from enhanced_training_data.json."""
        try:
            data_path = os.path.join('data', 'enhanced_training_data.json')
            with open(data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            logger.info(f"Loaded {len(data)} training examples")
            return data
        except FileNotFoundError:
            logger.warning("Training data not found, using synthetic data")
            return self._generate_synthetic_data()
    
    def _generate_synthetic_data(self) -> List[Dict]:
        """Generate synthetic training data for each intent."""
        synthetic_data = []
        
        intent_examples = {
            'transfer_request': [
                "Transfer me to billing", "Connect me to technical support",
                "I need to speak to a manager", "Put me through to sales",
                "Can you transfer this call?"
            ],
            'message_taking': [
                "Take a message for John", "Tell him I called",
                "Can you leave a note?", "Please inform the manager",
                "Let them know I'll call back"
            ],
            'greeting': [
                "Hello", "Good morning", "Hi there", "Good afternoon",
                "Hey", "Greetings", "Good evening"
            ],
            'agent_availability': [
                "Is anyone available?", "Can someone help me?",
                "Are you there?", "Is an agent free?",
                "Can I speak to someone?"
            ],
            'emergency': [
                "This is urgent!", "Emergency situation",
                "I need immediate help", "Critical issue",
                "URGENT: System failure"
            ],
            'technical_support': [
                "I have a technical problem", "My system isn't working",
                "Technical issue with my account", "Software bug",
                "Need tech help"
            ],
            'appointment_booking': [
                "I want to schedule an appointment", "Book a meeting",
                "Set up a consultation", "Schedule a call",
                "Make an appointment"
            ],
            'complaint': [
                "I want to file a complaint", "I'm not satisfied",
                "This service is terrible", "I have a problem",
                "I'm unhappy with the service"
            ],
            'goodbye': [
                "Goodbye", "Thank you, bye", "See you later",
                "Have a good day", "Thanks for your help"
            ],
            'information_request': [
                "What services do you offer?", "Tell me about your products",
                "I need information", "Can you explain?",
                "What are your hours?"
            ]
        }
        
        for intent, examples in intent_examples.items():
            for example in examples:
                synthetic_data.append({
                    'text': example,
                    'intent': intent
                })
        
        logger.info(f"Generated {len(synthetic_data)} synthetic examples")
        return synthetic_data
    
    def prepare_dataset(self, data: List[Dict], tokenizer) -> Dataset:
        """Prepare dataset for training."""
        texts = [item['text'] for item in data]
        labels = [self.label_to_id[item['intent']] for item in data]
        
        # Tokenize texts
        encodings = tokenizer(texts, truncation=True, padding=True, max_length=128)
        
        # Create dataset
        dataset = Dataset.from_dict({
            'input_ids': encodings['input_ids'],
            'attention_mask': encodings['attention_mask'],
            'labels': labels
        })
        
        return dataset
    
    def fine_tune_model(self, model_name: str = "distilbert-base-uncased") -> Tuple[str, Dict]:
        """Fine-tune a transformer model for intent classification."""
        logger.info(f"Fine-tuning {model_name}...")
        
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(self.intent_labels)
        )
        
        # Load and prepare data
        training_data = self.load_training_data()
        train_dataset = self.prepare_dataset(training_data, tokenizer)
        
        # Training arguments optimized for our use case
        training_args = TrainingArguments(
            output_dir=f'./fine_tuned_{model_name.replace("/", "_")}',
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            warmup_steps=100,
            weight_decay=0.01,
            learning_rate=2e-5,
            logging_dir='./logs',
            logging_steps=10,
            save_strategy="epoch",
            evaluation_strategy="no",  # No validation set for now
            load_best_model_at_end=False,
            metric_for_best_model="accuracy",
            greater_is_better=True,
        )
        
        # Create trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            tokenizer=tokenizer,
        )
        
        # Train the model
        start_time = time.time()
        trainer.train()
        training_time = time.time() - start_time
        
        # Save the fine-tuned model
        model_save_path = f'./fine_tuned_{model_name.replace("/", "_")}'
        trainer.save_model(model_save_path)
        tokenizer.save_pretrained(model_save_path)
        
        logger.info(f"Model fine-tuned and saved to {model_save_path}")
        
        # Evaluate on test samples
        accuracy = self._evaluate_model(model_save_path)
        
        results = {
            'model_name': model_name,
            'fine_tuned_path': model_save_path,
            'training_time': training_time,
            'test_accuracy': accuracy,
            'training_samples': len(training_data)
        }
        
        return model_save_path, results
    
    def _evaluate_model(self, model_path: str) -> float:
        """Evaluate fine-tuned model on test samples."""
        try:
            # Create pipeline for the fine-tuned model
            classifier = pipeline(
                "text-classification",
                model=model_path,
                tokenizer=model_path,
                device=0 if torch.cuda.is_available() else -1
            )
            
            correct = 0
            total = len(self.test_samples)
            
            for sample in self.test_samples:
                result = classifier(sample['text'])
                predicted_label = result[0]['label']
                
                # Convert LABEL_X back to intent name
                if predicted_label.startswith('LABEL_'):
                    label_id = int(predicted_label.split('_')[1])
                    predicted_intent = self.id_to_label.get(label_id, 'unknown')
                else:
                    predicted_intent = predicted_label
                
                if predicted_intent == sample['intent']:
                    correct += 1
            
            accuracy = correct / total
            logger.info(f"Test accuracy: {accuracy:.3f} ({correct}/{total})")
            return accuracy
            
        except Exception as e:
            logger.error(f"Error evaluating model: {e}")
            return 0.0
    
    def optimize_multiple_models(self) -> Dict:
        """Optimize multiple transformer models and compare results."""
        models_to_test = [
            "distilbert-base-uncased",
            "roberta-base",
            "microsoft/deberta-v3-base"
        ]
        
        results = {
            'optimization_timestamp': datetime.now().isoformat(),
            'models': {},
            'best_model': None,
            'best_accuracy': 0.0
        }
        
        for model_name in models_to_test:
            try:
                logger.info(f"\n{'='*60}")
                logger.info(f"Optimizing: {model_name}")
                logger.info(f"{'='*60}")
                
                model_path, model_results = self.fine_tune_model(model_name)
                results['models'][model_name] = model_results
                
                # Track best model
                if model_results['test_accuracy'] > results['best_accuracy']:
                    results['best_accuracy'] = model_results['test_accuracy']
                    results['best_model'] = model_name
                
                logger.info(f"✅ {model_name} completed with {model_results['test_accuracy']:.3f} accuracy")
                
            except Exception as e:
                logger.error(f"❌ Failed to optimize {model_name}: {e}")
                results['models'][model_name] = {'error': str(e)}
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = f"evaluation_results/focused_transformer_optimization_{timestamp}.json"
        os.makedirs("evaluation_results", exist_ok=True)
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"\n📊 OPTIMIZATION SUMMARY")
        logger.info(f"{'='*50}")
        logger.info(f"Best model: {results['best_model']}")
        logger.info(f"Best accuracy: {results['best_accuracy']:.3f}")
        logger.info(f"Results saved to: {results_path}")
        
        return results

def main():
    """Main function to run focused transformer optimization."""
    optimizer = FocusedTransformerOptimizer()
    results = optimizer.optimize_multiple_models()
    
    print("\n🎯 Focused Transformer Optimization Complete!")
    print(f"Best model: {results['best_model']} with {results['best_accuracy']:.3f} accuracy")

if __name__ == "__main__":
    main()