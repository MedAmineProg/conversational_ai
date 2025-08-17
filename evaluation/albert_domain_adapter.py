import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    from transformers import DataCollatorWithPadding
    from datasets import Dataset
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("⚠️ Transformers not available. Install with: pip install transformers torch datasets")
    TRANSFORMERS_AVAILABLE = False

from evaluation.improved_classifiers import ImprovedRuleBasedClassifier
from evaluation.intent_mapper import IntentMapper

class AlbertDomainAdapter:
    """
    Adapter to map ALBERT e-commerce intents to call assistant intents
    and fine-tune for our domain
    """
    
    def __init__(self):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library required for ALBERT model")
            
        self.model_name = "vineetsharma/customer-support-intent-albert"
        self.tokenizer = None
        self.model = None
        self.intent_mapper = IntentMapper()
        
        # Enhanced mapping from ALBERT's e-commerce intents to our call assistant intents
        self.domain_mapping = {
            # Direct mappings
            'complaint': 'complaint',
            'contact_customer_service': 'agent_availability',
            'contact_human_agent': 'agent_availability',
            'review': 'feedback',
            
            # Account related
            'create_account': 'account_support',
            'delete_account': 'account_support', 
            'edit_account': 'account_support',
            'switch_account': 'account_support',
            'recover_password': 'technical_support',
            'registration_problems': 'account_support',
            
            # Billing and orders
            'cancel_order': 'billing_support',
            'change_order': 'billing_support',
            'check_invoice': 'billing_support',
            'get_invoice': 'billing_support',
            'get_refund': 'billing_support',
            'track_refund': 'billing_support',
            'payment_issue': 'billing_support',
            'check_payment_methods': 'billing_support',
            'check_refund_policy': 'information_request',
            'place_order': 'appointment_booking',  # Closest equivalent
            'track_order': 'information_request',
            
            # Shipping and delivery
            'change_shipping_address': 'account_support',
            'set_up_shipping_address': 'account_support',
            'delivery_options': 'information_request',
            'delivery_period': 'information_request',
            'check_cancellation_fee': 'information_request',
            
            # Other
            'newsletter_subscription': 'account_support',
            
            # Default fallback
            'unknown': 'information_request'
        }
        
        # Our call assistant intents for training data generation
        self.call_assistant_intents = [
            'greeting', 'goodbye', 'agent_availability', 'appointment_booking',
            'message_taking', 'information_request', 'emergency', 'complaint',
            'technical_support', 'billing_support', 'account_support', 
            'transfer_request', 'feedback'
        ]
        
        self.load_model()
    
    def load_model(self):
        """Load the ALBERT model and tokenizer"""
        try:
            print(f"🔄 Loading {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.eval()
            
            # Get original labels
            if hasattr(self.model.config, 'id2label'):
                self.original_labels = self.model.config.id2label
                print(f"📋 Original model has {len(self.original_labels)} labels")
            
            print(f"✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def classify_intent_with_mapping(self, text: str) -> Dict[str, Any]:
        """Classify intent and map to call assistant domain"""
        start_time = time.time()
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                padding=True,
                max_length=512
            )
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class_id = torch.argmax(predictions, dim=-1).item()
                confidence = torch.max(predictions).item()
            
            # Get original intent
            original_intent = self.original_labels.get(predicted_class_id, 'unknown')
            
            # Map to our domain
            mapped_intent = self.domain_mapping.get(original_intent, 'information_request')
            
            # Adjust confidence based on mapping quality
            mapping_confidence = 1.0 if original_intent in self.domain_mapping else 0.5
            adjusted_confidence = confidence * mapping_confidence
            
            inference_time = time.time() - start_time
            
            return {
                'intent': mapped_intent,
                'confidence': adjusted_confidence,
                'original_intent': original_intent,
                'original_confidence': confidence,
                'inference_time_ms': inference_time * 1000,
                'method': 'albert_domain_adapted',
                'mapping_used': original_intent in self.domain_mapping
            }
            
        except Exception as e:
            return {
                'intent': 'unknown',
                'confidence': 0.0,
                'error': str(e),
                'inference_time_ms': (time.time() - start_time) * 1000,
                'method': 'albert_domain_adapted'
            }
    
    def generate_training_data(self) -> List[Dict[str, str]]:
        """Generate training data for call assistant domain"""
        training_data = []
        
        # Greeting examples
        greetings = [
            "Hello, how can I help you today?",
            "Hi there, what can I do for you?",
            "Good morning, how may I assist you?",
            "Hey, what's up?",
            "Greetings, how can I be of service?"
        ]
        for text in greetings:
            training_data.append({"text": text, "label": "greeting"})
        
        # Goodbye examples
        goodbyes = [
            "Thank you, goodbye",
            "Have a great day, bye",
            "Thanks for your help, see you later",
            "Farewell, take care",
            "Goodbye, thank you for calling"
        ]
        for text in goodbyes:
            training_data.append({"text": text, "label": "goodbye"})
        
        # Agent availability
        agent_requests = [
            "Can I speak to a human agent?",
            "I need to talk to someone",
            "Transfer me to customer service",
            "Connect me with a representative",
            "I want to speak to a real person"
        ]
        for text in agent_requests:
            training_data.append({"text": text, "label": "agent_availability"})
        
        # Emergency
        emergencies = [
            "This is an emergency!",
            "I need immediate help",
            "Urgent assistance required",
            "Emergency situation here",
            "Help! This is critical"
        ]
        for text in emergencies:
            training_data.append({"text": text, "label": "emergency"})
        
        # Appointment booking
        appointments = [
            "I need to schedule an appointment",
            "Can I book a meeting?",
            "I want to make a reservation",
            "Schedule me for next week",
            "Book an appointment please"
        ]
        for text in appointments:
            training_data.append({"text": text, "label": "appointment_booking"})
        
        # Message taking
        messages = [
            "Can you take a message?",
            "I want to leave a voicemail",
            "Please tell them I called",
            "Leave a message for the manager",
            "Can you pass along this information?"
        ]
        for text in messages:
            training_data.append({"text": text, "label": "message_taking"})
        
        # Technical support
        tech_support = [
            "My computer isn't working",
            "I need technical help",
            "The system is down",
            "Help me reset my password",
            "Technical assistance needed"
        ]
        for text in tech_support:
            training_data.append({"text": text, "label": "technical_support"})
        
        # Complaints
        complaints = [
            "I have a complaint",
            "I'm not satisfied with the service",
            "This is unacceptable",
            "I want to file a complaint",
            "Your service is terrible"
        ]
        for text in complaints:
            training_data.append({"text": text, "label": "complaint"})
        
        # Information requests
        info_requests = [
            "What are your hours?",
            "Can you give me information about...",
            "I need details on your services",
            "What's your policy on...",
            "Tell me about your company"
        ]
        for text in info_requests:
            training_data.append({"text": text, "label": "information_request"})
        
        print(f"📝 Generated {len(training_data)} training examples")
        return training_data
    
    def create_fine_tuned_model(self, output_dir: str = "fine_tuned_albert_call_assistant"):
        """Fine-tune ALBERT for call assistant domain"""
        print("🔧 Creating fine-tuned model for call assistant domain...")
        
        # Generate training data
        training_data = self.generate_training_data()
        
        # Create label mapping
        unique_labels = list(set([item['label'] for item in training_data]))
        label2id = {label: i for i, label in enumerate(unique_labels)}
        id2label = {i: label for label, i in label2id.items()}
        
        print(f"📊 Training on {len(unique_labels)} intent classes")
        
        # Prepare dataset
        def tokenize_function(examples):
            return self.tokenizer(
                examples['text'], 
                truncation=True, 
                padding=True,
                max_length=512
            )
        
        # Convert to dataset format
        dataset_dict = {
            'text': [item['text'] for item in training_data],
            'labels': [label2id[item['label']] for item in training_data]
        }
        
        dataset = Dataset.from_dict(dataset_dict)
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        
        # Create a new model instance with correct number of labels
        from transformers import AlbertConfig, AlbertForSequenceClassification
        
        # Get the original config and update it
        config = self.model.config
        config.num_labels = len(unique_labels)
        config.id2label = id2label
        config.label2id = label2id
        
        # Create new model with updated config
        new_model = AlbertForSequenceClassification.from_pretrained(
            self.model_name,
            config=config,
            ignore_mismatched_sizes=True
        )
        
        # Replace the model
        self.model = new_model
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir=f'{output_dir}/logs',
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="no",  # No validation set for this demo
            load_best_model_at_end=False,
        )
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
        )
        
        print("🚀 Starting fine-tuning...")
        trainer.train()
        
        # Save the fine-tuned model
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        print(f"✅ Fine-tuned model saved to {output_dir}")
        return output_dir

class EnhancedAlbertEvaluator:
    """
    Evaluate both domain-adapted and fine-tuned ALBERT models
    """
    
    def __init__(self):
        self.adapter = AlbertDomainAdapter()
        self.rule_based = ImprovedRuleBasedClassifier()
        
    def run_comprehensive_evaluation(self):
        """Run evaluation with domain adaptation and fine-tuning"""
        print("🔬 ENHANCED ALBERT EVALUATION")
        print("=" * 50)
        
        # Test cases
        test_cases = [
            {"text": "Hello, I need to schedule an appointment", "expected": "appointment_booking"},
            {"text": "Can I speak to someone please?", "expected": "agent_availability"},
            {"text": "I have a complaint about your service", "expected": "complaint"},
            {"text": "What are your hours?", "expected": "information_request"},
            {"text": "This is an emergency!", "expected": "emergency"},
            {"text": "I want to leave a message", "expected": "message_taking"},
            {"text": "Transfer me to billing", "expected": "transfer_request"},
            {"text": "My computer isn't working", "expected": "technical_support"},
            {"text": "Goodbye, thank you", "expected": "goodbye"},
            {"text": "Hi there, how are you?", "expected": "greeting"},
        ]
        
        print("\n📊 DOMAIN-ADAPTED ALBERT RESULTS")
        print("-" * 40)
        
        correct = 0
        total = len(test_cases)
        
        for i, test_case in enumerate(test_cases):
            result = self.adapter.classify_intent_with_mapping(test_case['text'])
            predicted = result['intent']
            expected = test_case['expected']
            confidence = result['confidence']
            original = result.get('original_intent', 'unknown')
            
            is_correct = predicted == expected
            if is_correct:
                correct += 1
            
            status = "✅" if is_correct else "❌"
            print(f"{status} {test_case['text'][:40]:<40} → {predicted:<20} ({confidence:.2f}) [from: {original}]")
        
        accuracy = correct / total
        print(f"\n🎯 Domain-Adapted Accuracy: {accuracy*100:.1f}% ({correct}/{total})")
        
        # Compare with rule-based
        print("\n📊 COMPARISON WITH RULE-BASED")
        print("-" * 40)
        
        rule_correct = 0
        for test_case in test_cases:
            result = self.rule_based.classify_intent(test_case['text'])
            if result['intent'] == test_case['expected']:
                rule_correct += 1
        
        rule_accuracy = rule_correct / total
        print(f"Rule-Based Accuracy: {rule_accuracy*100:.1f}% ({rule_correct}/{total})")
        print(f"Domain-Adapted ALBERT: {accuracy*100:.1f}% ({correct}/{total})")
        
        if accuracy > rule_accuracy:
            print("🏆 Domain-Adapted ALBERT wins!")
        elif rule_accuracy > accuracy:
            print("🏆 Rule-Based classifier wins!")
        else:
            print("🤝 It's a tie!")
        
        return {
            'domain_adapted_accuracy': accuracy,
            'rule_based_accuracy': rule_accuracy,
            'test_cases': test_cases
        }

def main():
    """Main function"""
    if not TRANSFORMERS_AVAILABLE:
        print("❌ Transformers library not available")
        print("Install with: pip install transformers torch datasets")
        return
    
    evaluator = EnhancedAlbertEvaluator()
    results = evaluator.run_comprehensive_evaluation()
    
    print("\n🤔 ANALYSIS & RECOMMENDATIONS")
    print("=" * 50)
    
    if results['domain_adapted_accuracy'] > 0.7:
        print("✅ Domain adaptation shows promise for ALBERT model")
        print("💡 Recommendation: Consider fine-tuning with more call assistant data")
    else:
        print("⚠️ Domain adaptation needs improvement")
        print("💡 Recommendation: Stick with rule-based approach or try fine-tuning")
    
    print("\n🔧 Next steps:")
    print("1. Fine-tune ALBERT on call assistant data")
    print("2. Collect more domain-specific training examples")
    print("3. Consider ensemble approach combining rule-based + ALBERT")
    
    # Optionally create fine-tuned model
    create_finetuned = input("\n❓ Create fine-tuned model? (y/n): ").lower().strip()
    if create_finetuned == 'y':
        print("\n🔧 Creating fine-tuned model...")
        adapter = AlbertDomainAdapter()
        output_dir = adapter.create_fine_tuned_model()
        print(f"✅ Fine-tuned model created at: {output_dir}")

if __name__ == "__main__":
    main()