import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import random

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification, 
        Trainer, TrainingArguments, DataCollatorWithPadding,
        get_linear_schedule_with_warmup
    )
    from datasets import Dataset, load_dataset
    import torch
    from torch.optim import AdamW
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("⚠️ Transformers not available. Install with: pip install transformers torch datasets")
    TRANSFORMERS_AVAILABLE = False

from evaluation.improved_classifiers import ImprovedRuleBasedClassifier

class BitextDatasetProcessor:
    """
    Process Bitext customer support dataset for call assistant training
    """
    
    def __init__(self):
        # Mapping from Bitext intents to call assistant intents
        self.intent_mapping = {
            # Direct mappings
            'greeting': 'greeting',
            'goodbye': 'goodbye',
            'human_agent': 'agent_availability',
            'contact_human_agent': 'agent_availability',
            'speak_agent': 'agent_availability',
            'emergency': 'emergency',
            'complaint': 'complaint',
            'complain': 'complaint',
            'technical_support': 'technical_support',
            'tech_support': 'technical_support',
            'billing': 'billing_support',
            'billing_question': 'billing_support',
            'account': 'account_support',
            'account_access': 'account_support',
            'update_account': 'account_support',
            'transfer': 'transfer_request',
            'transfer_call': 'transfer_request',
            'appointment': 'appointment_booking',
            'schedule': 'appointment_booking',
            'book_appointment': 'appointment_booking',
            'message': 'message_taking',
            'leave_message': 'message_taking',
            'voicemail': 'message_taking',
            'information': 'information_request',
            'info': 'information_request',
            'hours': 'information_request',
            'business_hours': 'information_request',
            'feedback': 'feedback',
            'review': 'feedback',
            'rating': 'feedback',
            
            # Common customer support intents that map to information_request
            'product_info': 'information_request',
            'service_info': 'information_request',
            'policy': 'information_request',
            'warranty': 'information_request',
            'return_policy': 'information_request',
            'shipping': 'information_request',
            'delivery': 'information_request',
            'price': 'information_request',
            'cost': 'information_request',
            'payment': 'billing_support',
            'refund': 'billing_support',
            'cancel': 'account_support',
            'cancellation': 'account_support',
            'change_order': 'account_support',
            'modify': 'account_support',
            'update': 'account_support',
            'status': 'information_request',
            'order_status': 'information_request',
            'track': 'information_request',
            'tracking': 'information_request'
        }
        
        # Call assistant specific intents
        self.call_assistant_intents = [
            'greeting', 'goodbye', 'agent_availability', 'emergency',
            'appointment_booking', 'message_taking', 'technical_support',
            'complaint', 'information_request', 'transfer_request',
            'billing_support', 'account_support', 'feedback'
        ]
    
    def load_bitext_dataset(self) -> Optional[Dataset]:
        """Load the Bitext customer support dataset"""
        try:
            print("🔄 Loading Bitext customer support dataset...")
            dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
            print(f"✅ Loaded {len(dataset['train'])} training examples")
            return dataset['train']
        except Exception as e:
            print(f"❌ Failed to load Bitext dataset: {e}")
            return None
    
    def map_intent(self, original_intent: str) -> str:
        """Map Bitext intent to call assistant intent"""
        # Clean and normalize intent
        clean_intent = original_intent.lower().strip().replace(' ', '_')
        
        # Direct mapping
        if clean_intent in self.intent_mapping:
            return self.intent_mapping[clean_intent]
        
        # Fuzzy matching for common patterns
        if 'agent' in clean_intent or 'human' in clean_intent or 'representative' in clean_intent:
            return 'agent_availability'
        elif 'appointment' in clean_intent or 'schedule' in clean_intent or 'book' in clean_intent:
            return 'appointment_booking'
        elif 'message' in clean_intent or 'voicemail' in clean_intent:
            return 'message_taking'
        elif 'transfer' in clean_intent or 'connect' in clean_intent:
            return 'transfer_request'
        elif 'billing' in clean_intent or 'payment' in clean_intent or 'invoice' in clean_intent:
            return 'billing_support'
        elif 'account' in clean_intent or 'profile' in clean_intent:
            return 'account_support'
        elif 'technical' in clean_intent or 'tech' in clean_intent or 'support' in clean_intent:
            return 'technical_support'
        elif 'complaint' in clean_intent or 'complain' in clean_intent:
            return 'complaint'
        elif 'emergency' in clean_intent or 'urgent' in clean_intent:
            return 'emergency'
        elif 'feedback' in clean_intent or 'review' in clean_intent:
            return 'feedback'
        elif 'hello' in clean_intent or 'hi' in clean_intent or 'greeting' in clean_intent:
            return 'greeting'
        elif 'bye' in clean_intent or 'goodbye' in clean_intent:
            return 'goodbye'
        else:
            return 'information_request'  # Default fallback
    
    def process_dataset(self, dataset: Dataset, max_samples: int = 2000) -> List[Dict[str, str]]:
        """Process Bitext dataset for call assistant training"""
        processed_data = []
        intent_counts = {intent: 0 for intent in self.call_assistant_intents}
        
        print(f"🔄 Processing dataset with max {max_samples} samples...")
        
        for i, example in enumerate(dataset):
            if i >= max_samples:
                break
                
            # Extract text and intent
            text = example.get('instruction', '') or example.get('text', '')
            original_intent = example.get('category', '') or example.get('intent', '')
            
            if not text or not original_intent:
                continue
            
            # Map to call assistant intent
            mapped_intent = self.map_intent(original_intent)
            intent_counts[mapped_intent] += 1
            
            processed_data.append({
                'text': text.strip(),
                'label': mapped_intent,
                'original_intent': original_intent
            })
        
        print(f"📊 Processed {len(processed_data)} examples")
        print("Intent distribution:")
        for intent, count in sorted(intent_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  {intent}: {count}")
        
        return processed_data
    
    def balance_dataset(self, data: List[Dict[str, str]], min_samples_per_intent: int = 50) -> List[Dict[str, str]]:
        """Balance dataset by ensuring minimum samples per intent"""
        intent_groups = {}
        for item in data:
            intent = item['label']
            if intent not in intent_groups:
                intent_groups[intent] = []
            intent_groups[intent].append(item)
        
        balanced_data = []
        
        for intent, samples in intent_groups.items():
            if len(samples) >= min_samples_per_intent:
                # Randomly sample if we have too many
                selected = random.sample(samples, min_samples_per_intent)
            else:
                # Use all samples and augment if needed
                selected = samples[:]
                while len(selected) < min_samples_per_intent:
                    # Simple augmentation: add variations
                    original = random.choice(samples)
                    augmented_text = self.augment_text(original['text'])
                    selected.append({
                        'text': augmented_text,
                        'label': intent,
                        'original_intent': f"augmented_{original['original_intent']}"
                    })
            
            balanced_data.extend(selected)
        
        random.shuffle(balanced_data)
        print(f"🎯 Balanced dataset: {len(balanced_data)} samples")
        return balanced_data
    
    def augment_text(self, text: str) -> str:
        """Simple text augmentation"""
        augmentations = [
            lambda x: x.replace('I', 'I really'),
            lambda x: x.replace('can you', 'could you please'),
            lambda x: x.replace('help', 'assist'),
            lambda x: x.replace('need', 'require'),
            lambda x: f"Excuse me, {x.lower()}",
            lambda x: f"{x} Please help.",
            lambda x: x.replace('?', ' if possible?'),
        ]
        
        augmentation = random.choice(augmentations)
        try:
            return augmentation(text)
        except:
            return text

class BitextTransformerTrainer:
    """
    Advanced transformer trainer using Bitext dataset
    """
    
    def __init__(self, model_name: str = "distilbert-base-uncased"):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library required")
            
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.processor = BitextDatasetProcessor()
        
    def prepare_model(self, num_labels: int):
        """Prepare model and tokenizer"""
        print(f"🔄 Loading {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            ignore_mismatched_sizes=True
        )
        print(f"✅ Model prepared with {num_labels} labels")
    
    def train_on_bitext(self, output_dir: str, max_samples: int = 2000) -> str:
        """Train transformer on Bitext dataset"""
        print("🚀 Starting Bitext-enhanced transformer training...")
        
        # Load and process dataset
        raw_dataset = self.processor.load_bitext_dataset()
        if not raw_dataset:
            raise ValueError("Could not load Bitext dataset")
        
        processed_data = self.processor.process_dataset(raw_dataset, max_samples)
        balanced_data = self.processor.balance_dataset(processed_data, min_samples_per_intent=80)
        
        # Create label mapping
        unique_labels = list(set([item['label'] for item in balanced_data]))
        label2id = {label: i for i, label in enumerate(unique_labels)}
        id2label = {i: label for label, i in label2id.items()}
        
        # Prepare model
        self.prepare_model(len(unique_labels))
        self.model.config.id2label = id2label
        self.model.config.label2id = label2id
        
        # Convert to dataset format
        dataset_dict = {
            'text': [item['text'] for item in balanced_data],
            'labels': [label2id[item['label']] for item in balanced_data]
        }
        
        dataset = Dataset.from_dict(dataset_dict)
        
        # Prepare dataset with proper tokenization
        def tokenize_function(examples):
            # Handle both single examples and batches
            texts = examples['text'] if isinstance(examples['text'], list) else [examples['text']]
            
            tokenized = self.tokenizer(
                texts,
                truncation=True,
                padding='max_length',
                max_length=512,
                return_tensors=None  # Don't return tensors yet
            )
            
            return tokenized
        
        tokenized_dataset = dataset.map(
            tokenize_function, 
            batched=True,
            remove_columns=['text']  # Remove original text column
        )
        
        # Advanced training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=4,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            warmup_steps=100,
            weight_decay=0.01,
            learning_rate=2e-5,
            logging_dir=f'{output_dir}/logs',
            logging_steps=50,
            save_strategy="epoch",
            eval_strategy="no",
            load_best_model_at_end=False,
            gradient_accumulation_steps=2,
            fp16=True,
            dataloader_drop_last=False,
            remove_unused_columns=False,
        )
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
        )
        
        print(f"📊 Training on {len(tokenized_dataset)} examples with {len(unique_labels)} labels")
        trainer.train()
        
        # Save the model
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        # Save label mapping
        with open(f"{output_dir}/label_mapping.json", 'w') as f:
            json.dump({'label2id': label2id, 'id2label': id2label}, f, indent=2)
        
        print(f"✅ Bitext training complete. Model saved to {output_dir}")
        return output_dir

class BitextEnhancedClassifier:
    """
    Enhanced classifier using Bitext-trained transformer for fallback
    """
    
    def __init__(self, transformer_model_path: str = None):
        self.rule_based = ImprovedRuleBasedClassifier()
        self.transformer_model_path = transformer_model_path
        self.transformer_model = None
        self.transformer_tokenizer = None
        self.label_mapping = None
        
        # Optimized confidence thresholds based on evaluation
        self.high_confidence_threshold = 0.75
        self.medium_confidence_threshold = 0.45
        
        if transformer_model_path and TRANSFORMERS_AVAILABLE:
            self.load_transformer_model()
    
    def load_transformer_model(self):
        """Load the Bitext-trained transformer model"""
        try:
            print(f"🔄 Loading Bitext-enhanced transformer from {self.transformer_model_path}...")
            self.transformer_tokenizer = AutoTokenizer.from_pretrained(self.transformer_model_path)
            self.transformer_model = AutoModelForSequenceClassification.from_pretrained(self.transformer_model_path)
            self.transformer_model.eval()
            
            # Load label mapping
            with open(f"{self.transformer_model_path}/label_mapping.json", 'r') as f:
                self.label_mapping = json.load(f)
            
            print("✅ Bitext-enhanced transformer loaded successfully")
        except Exception as e:
            print(f"⚠️ Could not load transformer model: {e}")
    
    def classify_with_transformer(self, text: str) -> Dict[str, Any]:
        """Classify using Bitext-trained transformer"""
        if not self.transformer_model:
            return {'intent': 'unknown', 'confidence': 0.0, 'method': 'transformer_unavailable'}
        
        start_time = time.time()
        
        try:
            inputs = self.transformer_tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512
            )
            
            with torch.no_grad():
                outputs = self.transformer_model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class_id = torch.argmax(predictions, dim=-1).item()
                confidence = torch.max(predictions).item()
            
            intent = self.label_mapping['id2label'].get(str(predicted_class_id), 'unknown')
            
            return {
                'intent': intent,
                'confidence': confidence,
                'inference_time_ms': (time.time() - start_time) * 1000,
                'method': 'bitext_transformer'
            }
            
        except Exception as e:
            return {
                'intent': 'unknown',
                'confidence': 0.0,
                'error': str(e),
                'inference_time_ms': (time.time() - start_time) * 1000,
                'method': 'bitext_transformer'
            }
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Intelligent classification with Bitext-enhanced fallback"""
        # First, try rule-based
        rule_result = self.rule_based.classify_intent(text)
        rule_confidence = rule_result['confidence']
        
        # High confidence: use rule-based
        if rule_confidence >= self.high_confidence_threshold:
            rule_result['method'] = 'rule_based_high_confidence'
            return rule_result
        
        # Medium confidence: use ensemble with Bitext transformer
        elif rule_confidence >= self.medium_confidence_threshold:
            if self.transformer_model:
                transformer_result = self.classify_with_transformer(text)
                
                # Smart ensemble logic
                if rule_result['intent'] == transformer_result['intent']:
                    # Agreement: boost confidence
                    combined_confidence = min(1.0, (rule_confidence + transformer_result['confidence']) / 2 * 1.3)
                    return {
                        'intent': rule_result['intent'],
                        'confidence': combined_confidence,
                        'method': 'bitext_ensemble_agreement',
                        'rule_confidence': rule_confidence,
                        'transformer_confidence': transformer_result['confidence']
                    }
                else:
                    # Disagreement: use weighted average based on confidence
                    if transformer_result['confidence'] > 0.7:  # High transformer confidence
                        return {
                            'intent': transformer_result['intent'],
                            'confidence': transformer_result['confidence'],
                            'method': 'bitext_transformer_override',
                            'rule_confidence': rule_confidence,
                            'transformer_confidence': transformer_result['confidence']
                        }
                    else:
                        rule_result['method'] = 'rule_based_ensemble_fallback'
                        return rule_result
            else:
                rule_result['method'] = 'rule_based_medium_confidence'
                return rule_result
        
        # Low confidence: prefer Bitext transformer
        else:
            if self.transformer_model:
                transformer_result = self.classify_with_transformer(text)
                if transformer_result['confidence'] > 0.3:  # Even low transformer confidence is better
                    transformer_result['method'] = 'bitext_transformer_fallback'
                    return transformer_result
            
            # Last resort: rule-based with low confidence flag
            rule_result['method'] = 'rule_based_last_resort'
            return rule_result

def main():
    """Main function to demonstrate Bitext-enhanced optimization"""
    if not TRANSFORMERS_AVAILABLE:
        print("❌ Transformers library not available")
        print("Install with: pip install transformers torch datasets")
        return
    
    print("🔬 BITEXT-ENHANCED TRANSFORMER OPTIMIZATION")
    print("=" * 60)
    
    # Train Bitext-enhanced transformer
    trainer = BitextTransformerTrainer("distilbert-base-uncased")
    model_path = trainer.train_on_bitext(
        output_dir="bitext_enhanced_distilbert",
        max_samples=3000  # Use more data for better performance
    )
    
    print("\n🧪 Testing Bitext-Enhanced Classifier...")
    
    # Test enhanced classifier
    enhanced_classifier = BitextEnhancedClassifier(model_path)
    
    test_cases = [
        "Hello, I need help with my account",
        "Can you transfer me to a human agent?",
        "I have a complaint about your service quality",
        "This is an emergency, I need immediate assistance",
        "I want to schedule an appointment for next week",
        "My internet connection is not working",
        "Thank you for your help, have a great day",
        "I need to update my billing information",
        "What are your business hours?",
        "Can you take a message for the manager?",
        "I want to leave feedback about my experience",
        "Help me troubleshoot this technical issue"
    ]
    
    print("\n📊 BITEXT-ENHANCED CLASSIFICATION RESULTS")
    print("-" * 60)
    
    for text in test_cases:
        result = enhanced_classifier.classify_intent(text)
        print(f"Text: {text[:45]:<45}")
        print(f"  → {result['intent']:<20} ({result['confidence']:.3f}) [{result['method']}]")
        if 'transformer_confidence' in result:
            print(f"    Rule: {result['rule_confidence']:.3f}, Transformer: {result['transformer_confidence']:.3f}")
        print()
    
    print("✅ Bitext-enhanced optimization complete!")
    print(f"📁 Model saved to: {model_path}")
    print("\n💡 Key improvements:")
    print("  - Trained on real customer support data (Bitext dataset)")
    print("  - Intelligent intent mapping to call assistant domain")
    print("  - Balanced dataset with augmentation")
    print("  - Smart ensemble strategy with confidence-based fallback")
    print("  - Optimized thresholds for better performance")

if __name__ == "__main__":
    main()