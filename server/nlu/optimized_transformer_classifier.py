import re
import torch
import numpy as np
from typing import Tuple, Dict, Any, Optional, List
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    pipeline, Trainer, TrainingArguments
)
from datasets import Dataset
import logging
from functools import lru_cache
import threading
import json
import os
from datetime import datetime
from sklearn.metrics import accuracy_score, classification_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Intent definitions
INTENT_APPOINTMENT_BOOKING = "appointment_booking"
INTENT_TECHNICAL_SUPPORT = "technical_support"
INTENT_INFORMATION_REQUEST = "information_request"
INTENT_GENERAL_INQUIRY = "general_inquiry"
INTENT_GREETING = "greeting"
INTENT_MESSAGE_TAKING = "message_taking"

ALL_INTENTS = [
    INTENT_APPOINTMENT_BOOKING, INTENT_TECHNICAL_SUPPORT, INTENT_INFORMATION_REQUEST,
    INTENT_GENERAL_INQUIRY, INTENT_GREETING, INTENT_MESSAGE_TAKING
]

class OptimizedModelCache:
    """Optimized singleton cache for transformer models"""
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self._models = {}
            self._tokenizers = {}
            self._pipelines = {}
            self._initialized = True
            logger.info("OptimizedModelCache initialized")
    
    def get_model_and_tokenizer(self, model_name: str):
        """Get cached model and tokenizer"""
        if model_name not in self._models:
            try:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info(f"Loading {model_name} on {device}...")
                
                self._tokenizers[model_name] = AutoTokenizer.from_pretrained(model_name)
                self._models[model_name] = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=len(ALL_INTENTS),
                    torch_dtype=torch.float16 if device == "cuda" else torch.float32
                ).to(device)
                
                logger.info(f"{model_name} loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load {model_name}: {e}")
                return None, None
        
        return self._models[model_name], self._tokenizers[model_name]
    
    def get_pipeline(self, model_name: str, task: str = "text-classification"):
        """Get cached pipeline"""
        cache_key = f"{model_name}_{task}"
        if cache_key not in self._pipelines:
            try:
                device = 0 if torch.cuda.is_available() else -1
                logger.info(f"Creating {task} pipeline for {model_name}...")
                
                self._pipelines[cache_key] = pipeline(
                    task,
                    model=model_name,
                    device=device,
                    torch_dtype=torch.float16 if device >= 0 else torch.float32,
                    batch_size=16 if device >= 0 else 4
                )
                
                logger.info(f"Pipeline created successfully")
            except Exception as e:
                logger.error(f"Failed to create pipeline: {e}")
                return None
        
        return self._pipelines[cache_key]

# Global cache instance
optimized_cache = OptimizedModelCache()

class OptimizedTransformerClassifier:
    """Optimized transformer-based intent classifier with multiple model options"""
    
    def __init__(self, model_name: str = "distilbert-base-uncased", confidence_threshold: float = 0.5):
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.intent_to_id = {intent: idx for idx, intent in enumerate(ALL_INTENTS)}
        self.id_to_intent = {idx: intent for intent, idx in self.intent_to_id.items()}
        
        # Model options with their characteristics
        self.model_options = {
            "distilbert-base-uncased": {
                "size": "small",
                "speed": "fast",
                "accuracy": "good",
                "description": "Lightweight, fast inference"
            },
            "roberta-base": {
                "size": "medium", 
                "speed": "medium",
                "accuracy": "better",
                "description": "Balanced performance"
            },
            "microsoft/deberta-v3-base": {
                "size": "medium",
                "speed": "medium", 
                "accuracy": "best",
                "description": "State-of-the-art accuracy"
            }
        }
        
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the transformer model"""
        try:
            # Try to load fine-tuned model first
            fine_tuned_path = f"./models/fine_tuned_{self.model_name.replace('/', '_')}"
            if os.path.exists(fine_tuned_path):
                logger.info(f"Loading fine-tuned model from {fine_tuned_path}")
                self.model, self.tokenizer = optimized_cache.get_model_and_tokenizer(fine_tuned_path)
            else:
                # Load pre-trained model
                logger.info(f"Loading pre-trained model: {self.model_name}")
                self.pipeline = optimized_cache.get_pipeline(self.model_name)
                
                if self.pipeline is None:
                    # Fallback to direct model loading
                    self.model, self.tokenizer = optimized_cache.get_model_and_tokenizer(self.model_name)
                    
        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")
            # Fallback to DistilBERT
            if self.model_name != "distilbert-base-uncased":
                logger.info("Falling back to DistilBERT...")
                self.model_name = "distilbert-base-uncased"
                self._initialize_model()
    
    @lru_cache(maxsize=256)
    def classify_text(self, text: str) -> Tuple[str, float]:
        """Classify text using optimized transformer approach"""
        if not text or not text.strip():
            return INTENT_GENERAL_INQUIRY, 0.1
        
        text = text.strip()
        
        try:
            if self.pipeline:
                # Use pipeline for inference
                results = self.pipeline(text, top_k=None)
                
                # Handle different pipeline output formats
                if isinstance(results, list) and len(results) > 0:
                    if isinstance(results[0], dict):
                        # Standard format: [{'label': 'LABEL_0', 'score': 0.9}]
                        best_result = max(results, key=lambda x: x['score'])
                        label = best_result['label']
                        score = best_result['score']
                        
                        # Convert label to intent
                        if label.startswith('LABEL_'):
                            label_id = int(label.split('_')[1])
                            intent = self.id_to_intent.get(label_id, INTENT_GENERAL_INQUIRY)
                        else:
                            intent = label if label in ALL_INTENTS else INTENT_GENERAL_INQUIRY
                        
                        return intent, score
                        
            elif self.model and self.tokenizer:
                # Direct model inference
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=512
                )
                
                # Move to same device as model
                device = next(self.model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probabilities = torch.softmax(outputs.logits, dim=-1)
                    
                    max_prob, predicted_id = torch.max(probabilities, dim=-1)
                    intent = self.id_to_intent[predicted_id.item()]
                    confidence = max_prob.item()
                    
                    return intent, confidence
                    
        except Exception as e:
            logger.error(f"Error in transformer classification: {e}")
        
        return INTENT_GENERAL_INQUIRY, 0.3
    
    def classify_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        """Batch classification for improved efficiency"""
        if not texts:
            return []
        
        results = []
        
        try:
            if self.pipeline:
                # Use pipeline batch processing
                batch_results = self.pipeline(texts, batch_size=16, top_k=None)
                
                for result in batch_results:
                    if isinstance(result, list) and len(result) > 0:
                        best = max(result, key=lambda x: x['score'])
                        label = best['label']
                        score = best['score']
                        
                        if label.startswith('LABEL_'):
                            label_id = int(label.split('_')[1])
                            intent = self.id_to_intent.get(label_id, INTENT_GENERAL_INQUIRY)
                        else:
                            intent = label if label in ALL_INTENTS else INTENT_GENERAL_INQUIRY
                        
                        results.append((intent, score))
                    else:
                        results.append((INTENT_GENERAL_INQUIRY, 0.3))
                        
            elif self.model and self.tokenizer:
                # Direct batch inference
                inputs = self.tokenizer(
                    texts,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=512
                )
                
                device = next(self.model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probabilities = torch.softmax(outputs.logits, dim=-1)
                    
                    max_probs, predicted_ids = torch.max(probabilities, dim=-1)
                    
                    for pred_id, confidence in zip(predicted_ids, max_probs):
                        intent = self.id_to_intent[pred_id.item()]
                        results.append((intent, confidence.item()))
            
        except Exception as e:
            logger.error(f"Error in batch classification: {e}")
            results = [(INTENT_GENERAL_INQUIRY, 0.3) for _ in texts]
        
        return results
    
    def fine_tune(self, training_data: List[Dict], validation_data: List[Dict] = None, 
                  output_dir: str = None, epochs: int = 3, learning_rate: float = 2e-5):
        """Fine-tune the model on domain-specific data"""
        if not self.model or not self.tokenizer:
            logger.error("Model not properly initialized for fine-tuning")
            return False
        
        try:
            # Prepare datasets
            train_texts = [item['text'] for item in training_data]
            train_labels = [self.intent_to_id[item['intent']] for item in training_data]
            
            train_dataset = Dataset.from_dict({
                'text': train_texts,
                'labels': train_labels
            })
            
            val_dataset = None
            if validation_data:
                val_texts = [item['text'] for item in validation_data]
                val_labels = [self.intent_to_id[item['intent']] for item in validation_data]
                val_dataset = Dataset.from_dict({
                    'text': val_texts,
                    'labels': val_labels
                })
            
            # Tokenize datasets
            def tokenize_function(examples):
                return self.tokenizer(
                    examples['text'],
                    truncation=True,
                    padding=True,
                    max_length=512
                )
            
            train_dataset = train_dataset.map(tokenize_function, batched=True)
            if val_dataset:
                val_dataset = val_dataset.map(tokenize_function, batched=True)
            
            # Set up training arguments
            if output_dir is None:
                output_dir = f"./models/fine_tuned_{self.model_name.replace('/', '_')}"
            
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=8,
                per_device_eval_batch_size=8,
                warmup_steps=100,
                weight_decay=0.01,
                learning_rate=learning_rate,
                logging_dir=f"{output_dir}/logs",
                logging_steps=50,
                evaluation_strategy="epoch" if val_dataset else "no",
                save_strategy="epoch",
                load_best_model_at_end=True if val_dataset else False,
                metric_for_best_model="eval_accuracy" if val_dataset else None,
                greater_is_better=True,
                save_total_limit=2,
                fp16=torch.cuda.is_available(),
                dataloader_num_workers=0,  # Avoid multiprocessing issues on Windows
            )
            
            # Define compute metrics function
            def compute_metrics(eval_pred):
                predictions, labels = eval_pred
                predictions = np.argmax(predictions, axis=1)
                return {
                    'accuracy': accuracy_score(labels, predictions)
                }
            
            # Initialize trainer
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                compute_metrics=compute_metrics if val_dataset else None,
            )
            
            # Train the model
            logger.info(f"Starting fine-tuning with {len(training_data)} samples...")
            trainer.train()
            
            # Save the model
            trainer.save_model()
            self.tokenizer.save_pretrained(output_dir)
            
            logger.info(f"Fine-tuning completed. Model saved to {output_dir}")
            
            # Update current model to use fine-tuned version
            self.model = trainer.model
            
            return True
            
        except Exception as e:
            logger.error(f"Error during fine-tuning: {e}")
            return False
    
    def evaluate(self, test_data: List[Dict]) -> Dict[str, Any]:
        """Evaluate model performance"""
        if not test_data:
            return {}
        
        texts = [item['text'] for item in test_data]
        true_labels = [item['intent'] for item in test_data]
        
        # Get predictions
        predictions = self.classify_batch(texts)
        predicted_labels = [pred[0] for pred in predictions]
        confidences = [pred[1] for pred in predictions]
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, predicted_labels)
        avg_confidence = np.mean(confidences)
        
        # Detailed classification report
        report = classification_report(
            true_labels, predicted_labels, 
            target_names=ALL_INTENTS,
            output_dict=True,
            zero_division=0
        )
        
        return {
            'accuracy': accuracy,
            'average_confidence': avg_confidence,
            'classification_report': report,
            'predictions': list(zip(texts, true_labels, predicted_labels, confidences))
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model"""
        info = {
            'model_name': self.model_name,
            'confidence_threshold': self.confidence_threshold,
            'num_intents': len(ALL_INTENTS),
            'intents': ALL_INTENTS,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu'
        }
        
        if self.model_name in self.model_options:
            info.update(self.model_options[self.model_name])
        
        return info

def compare_models(test_data: List[Dict], models_to_test: List[str] = None) -> Dict[str, Any]:
    """Compare performance of different transformer models"""
    if models_to_test is None:
        models_to_test = ["distilbert-base-uncased", "roberta-base", "microsoft/deberta-v3-base"]
    
    results = {}
    
    for model_name in models_to_test:
        logger.info(f"Testing {model_name}...")
        try:
            classifier = OptimizedTransformerClassifier(model_name=model_name)
            evaluation = classifier.evaluate(test_data)
            
            results[model_name] = {
                'accuracy': evaluation.get('accuracy', 0.0),
                'avg_confidence': evaluation.get('average_confidence', 0.0),
                'model_info': classifier.get_model_info()
            }
            
        except Exception as e:
            logger.error(f"Error testing {model_name}: {e}")
            results[model_name] = {'error': str(e)}
    
    return results

if __name__ == "__main__":
    # Test the optimized classifier
    test_phrases = [
        "Hello there, how are you?",
        "I want to speak to an agent please", 
        "Can you tell me your business hours?",
        "I'd like to leave a message for John Smith",
        "What's the price of your premium service?",
        "I have a complaint about my recent order",
        "Where are you located?",
        "Can I schedule an appointment for tomorrow?",
        "Thank you so much for your help",
        "Yes, that sounds good",
        "No, I don't think so"
    ]
    
    print("=== Optimized Transformer Classifier Test ===")
    
    # Test DistilBERT
    classifier = OptimizedTransformerClassifier(model_name="distilbert-base-uncased")
    print(f"\nModel Info: {classifier.get_model_info()}")
    
    for phrase in test_phrases:
        intent, confidence = classifier.classify_text(phrase)
        print(f"Text: '{phrase}'")
        print(f"Intent: {intent} (Confidence: {confidence:.3f})")
        print("-" * 50)
    
    # Test batch processing
    print("\n=== Batch Processing Test ===")
    batch_results = classifier.classify_batch(test_phrases)
    for phrase, (intent, confidence) in zip(test_phrases, batch_results):
        print(f"{phrase[:30]:<30} -> {intent} ({confidence:.3f})")