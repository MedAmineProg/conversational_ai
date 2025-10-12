import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AlbertTokenizer, AlbertForSequenceClassification,
    get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
)
import numpy as np
import json
import random
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
from datetime import datetime
import os
from typing import List, Dict, Tuple, Optional
import logging
from dataclasses import dataclass
from collections import Counter
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    """Advanced training configuration"""
    model_name: str = "albert-base-v2"
    max_length: int = 128
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 10
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    dropout_rate: float = 0.1
    label_smoothing: float = 0.1
    gradient_clipping: float = 1.0
    scheduler_type: str = "cosine"  # "linear", "cosine", "polynomial"
    use_focal_loss: bool = True
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    use_mixup: bool = True
    mixup_alpha: float = 0.2
    use_cutoff: bool = True
    cutoff_ratio: float = 0.1
    use_class_weights: bool = True
    early_stopping_patience: int = 3
    save_best_model: bool = True

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class LabelSmoothingLoss(nn.Module):
    """Label smoothing loss for better generalization"""
    def __init__(self, num_classes, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        
    def forward(self, inputs, targets):
        log_probs = nn.LogSoftmax(dim=1)(inputs)
        targets_one_hot = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
        targets_smooth = targets_one_hot * (1 - self.smoothing) + self.smoothing / self.num_classes
        loss = (-targets_smooth * log_probs).sum(dim=1).mean()
        return loss

class TextAugmenter:
    """Advanced text augmentation techniques"""
    
    def __init__(self):
        self.synonyms = {
            'hello': ['hi', 'hey', 'greetings', 'good morning', 'good afternoon'],
            'help': ['assist', 'support', 'aid', 'guidance'],
            'order': ['purchase', 'buy', 'transaction', 'request'],
            'cancel': ['stop', 'terminate', 'abort', 'discontinue'],
            'refund': ['return', 'reimburse', 'payback', 'money back'],
            'track': ['follow', 'monitor', 'trace', 'check status'],
            'delivery': ['shipping', 'shipment', 'transport', 'dispatch']
        }
    
    def synonym_replacement(self, text: str, n: int = 1) -> str:
        """Replace words with synonyms"""
        words = text.split()
        new_words = words.copy()
        
        for _ in range(n):
            random_word_idx = random.randint(0, len(words) - 1)
            random_word = words[random_word_idx].lower()
            
            if random_word in self.synonyms:
                synonym = random.choice(self.synonyms[random_word])
                new_words[random_word_idx] = synonym
        
        return ' '.join(new_words)
    
    def random_insertion(self, text: str, n: int = 1) -> str:
        """Insert random words"""
        words = text.split()
        filler_words = ['please', 'kindly', 'actually', 'really', 'just', 'maybe']
        
        for _ in range(n):
            new_word = random.choice(filler_words)
            random_idx = random.randint(0, len(words))
            words.insert(random_idx, new_word)
        
        return ' '.join(words)
    
    def random_swap(self, text: str, n: int = 1) -> str:
        """Swap random words"""
        words = text.split()
        
        for _ in range(n):
            if len(words) >= 2:
                idx1, idx2 = random.sample(range(len(words)), 2)
                words[idx1], words[idx2] = words[idx2], words[idx1]
        
        return ' '.join(words)
    
    def random_deletion(self, text: str, p: float = 0.1) -> str:
        """Delete words randomly"""
        words = text.split()
        if len(words) == 1:
            return text
        
        new_words = []
        for word in words:
            if random.random() > p:
                new_words.append(word)
        
        if len(new_words) == 0:
            return random.choice(words)
        
        return ' '.join(new_words)
    
    def augment_text(self, text: str, num_aug: int = 1) -> List[str]:
        """Apply multiple augmentation techniques"""
        augmented_texts = []
        
        for _ in range(num_aug):
            # Randomly choose augmentation technique
            aug_type = random.choice(['synonym', 'insertion', 'swap', 'deletion'])
            
            if aug_type == 'synonym':
                aug_text = self.synonym_replacement(text)
            elif aug_type == 'insertion':
                aug_text = self.random_insertion(text)
            elif aug_type == 'swap':
                aug_text = self.random_swap(text)
            else:  # deletion
                aug_text = self.random_deletion(text)
            
            augmented_texts.append(aug_text)
        
        return augmented_texts

class IntentDataset(Dataset):
    """Enhanced dataset with augmentation support"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128, augment=False, augmenter=None):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment
        self.augmenter = augmenter or TextAugmenter()
        
        # Apply augmentation if enabled
        if self.augment:
            self._apply_augmentation()
    
    def _apply_augmentation(self):
        """Apply data augmentation"""
        augmented_texts = []
        augmented_labels = []
        
        for text, label in zip(self.texts, self.labels):
            # Keep original
            augmented_texts.append(text)
            augmented_labels.append(label)
            
            # Add augmented versions
            aug_texts = self.augmenter.augment_text(text, num_aug=2)
            for aug_text in aug_texts:
                augmented_texts.append(aug_text)
                augmented_labels.append(label)
        
        self.texts = augmented_texts
        self.labels = augmented_labels
        logger.info(f"Dataset augmented from {len(self.texts)//3} to {len(self.texts)} samples")
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class AdvancedTransformerFinetuner:
    """Advanced transformer fine-tuning with sophisticated techniques"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize tokenizer
        self.tokenizer = AlbertTokenizer.from_pretrained(config.model_name)
        
        # Initialize augmenter
        self.augmenter = TextAugmenter()
        
        # Training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rates': []
        }
    
    def load_training_data(self, data_path: str) -> Tuple[List[str], List[int], Dict[int, str]]:
        """Load and prepare training data"""
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        texts = []
        labels = []
        intent_to_id = {}
        id_to_intent = {}
        
        # Create intent mappings
        unique_intents = list(set(item['intent'] for item in data))
        for i, intent in enumerate(unique_intents):
            intent_to_id[intent] = i
            id_to_intent[i] = intent
        
        # Prepare texts and labels
        for item in data:
            texts.append(item['text'])
            labels.append(intent_to_id[item['intent']])
        
        logger.info(f"Loaded {len(texts)} samples with {len(unique_intents)} intents")
        return texts, labels, id_to_intent
    
    def create_model(self, num_labels: int) -> AlbertForSequenceClassification:
        """Create and configure the model"""
        model = AlbertForSequenceClassification.from_pretrained(
            self.config.model_name,
            num_labels=num_labels,
            hidden_dropout_prob=self.config.dropout_rate,
            attention_probs_dropout_prob=self.config.dropout_rate
        )
        
        # Move to device
        model.to(self.device)
        
        return model
    
    def create_optimizer_and_scheduler(self, model, train_dataloader):
        """Create optimizer and learning rate scheduler"""
        # Optimizer with weight decay
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Calculate total steps
        total_steps = len(train_dataloader) * self.config.num_epochs
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        
        # Scheduler
        if self.config.scheduler_type == "linear":
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        elif self.config.scheduler_type == "cosine":
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        else:
            scheduler = None
        
        return optimizer, scheduler
    
    def create_loss_function(self, num_labels: int, class_weights=None):
        """Create advanced loss function"""
        if self.config.use_focal_loss:
            return FocalLoss(
                alpha=self.config.focal_alpha,
                gamma=self.config.focal_gamma
            )
        elif self.config.label_smoothing > 0:
            return LabelSmoothingLoss(
                num_classes=num_labels,
                smoothing=self.config.label_smoothing
            )
        else:
            if class_weights is not None:
                return nn.CrossEntropyLoss(weight=class_weights)
            else:
                return nn.CrossEntropyLoss()
    
    def mixup_data(self, x, y, alpha=1.0):
        """Apply mixup augmentation"""
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1
        
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(self.device)
        
        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam
    
    def mixup_criterion(self, criterion, pred, y_a, y_b, lam):
        """Mixup loss calculation"""
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
    
    def train_epoch(self, model, train_dataloader, optimizer, scheduler, criterion, epoch):
        """Train for one epoch with advanced techniques"""
        model.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        for batch_idx, batch in enumerate(train_dataloader):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            optimizer.zero_grad()
            
            # Apply mixup if enabled
            if self.config.use_mixup and random.random() < 0.5:
                mixed_input_ids, labels_a, labels_b, lam = self.mixup_data(
                    input_ids, labels, self.config.mixup_alpha
                )
                
                outputs = model(
                    input_ids=mixed_input_ids.long(),
                    attention_mask=attention_mask
                )
                
                loss = self.mixup_criterion(
                    criterion, outputs.logits, labels_a, labels_b, lam
                )
            else:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                loss = criterion(outputs.logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clipping > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.config.gradient_clipping
                )
            
            optimizer.step()
            
            if scheduler:
                scheduler.step()
                self.training_history['learning_rates'].append(
                    scheduler.get_last_lr()[0]
                )
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.logits, 1)
            total_predictions += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            
            total_loss += loss.item()
            
            if batch_idx % 10 == 0:
                logger.info(
                    f"Epoch {epoch}, Batch {batch_idx}/{len(train_dataloader)}, "
                    f"Loss: {loss.item():.4f}"
                )
        
        avg_loss = total_loss / len(train_dataloader)
        accuracy = correct_predictions / total_predictions
        
        return avg_loss, accuracy
    
    def validate(self, model, val_dataloader, criterion):
        """Validate the model"""
        model.eval()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            for batch in val_dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                loss = criterion(outputs.logits, labels)
                total_loss += loss.item()
                
                _, predicted = torch.max(outputs.logits, 1)
                total_predictions += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(val_dataloader)
        accuracy = correct_predictions / total_predictions
        
        return avg_loss, accuracy
    
    def train(self, train_texts, train_labels, val_texts, val_labels, id_to_intent):
        """Main training loop with advanced techniques"""
        num_labels = len(id_to_intent)
        
        # Calculate class weights if enabled
        class_weights = None
        if self.config.use_class_weights:
            label_counts = Counter(train_labels)
            total_samples = len(train_labels)
            class_weights = torch.tensor([
                total_samples / (num_labels * label_counts[i]) 
                for i in range(num_labels)
            ], dtype=torch.float).to(self.device)
        
        # Create datasets
        train_dataset = IntentDataset(
            train_texts, train_labels, self.tokenizer,
            max_length=self.config.max_length,
            augment=True, augmenter=self.augmenter
        )
        
        val_dataset = IntentDataset(
            val_texts, val_labels, self.tokenizer,
            max_length=self.config.max_length,
            augment=False
        )
        
        # Create dataloaders
        train_dataloader = DataLoader(
            train_dataset, batch_size=self.config.batch_size, shuffle=True
        )
        val_dataloader = DataLoader(
            val_dataset, batch_size=self.config.batch_size, shuffle=False
        )
        
        # Create model
        model = self.create_model(num_labels)
        
        # Create optimizer and scheduler
        optimizer, scheduler = self.create_optimizer_and_scheduler(model, train_dataloader)
        
        # Create loss function
        criterion = self.create_loss_function(num_labels, class_weights)
        
        # Training loop
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(self.config.num_epochs):
            logger.info(f"\nEpoch {epoch + 1}/{self.config.num_epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch(
                model, train_dataloader, optimizer, scheduler, criterion, epoch + 1
            )
            
            # Validate
            val_loss, val_acc = self.validate(model, val_dataloader, criterion)
            
            # Update history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_acc'].append(val_acc)
            
            logger.info(
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )
            
            # Early stopping and model saving
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                
                if self.config.save_best_model:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    model_path = f"advanced_finetuned_albert_{timestamp}.pt"
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'config': self.config,
                        'id_to_intent': id_to_intent,
                        'best_val_acc': best_val_acc,
                        'training_history': self.training_history
                    }, model_path)
                    logger.info(f"Best model saved to {model_path}")
            else:
                patience_counter += 1
                
                if patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                    break
        
        return model, self.training_history
    
    def plot_training_history(self, save_path=None):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss plot
        axes[0, 0].plot(self.training_history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.training_history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy plot
        axes[0, 1].plot(self.training_history['train_acc'], label='Train Acc')
        axes[0, 1].plot(self.training_history['val_acc'], label='Val Acc')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning rate plot
        if self.training_history['learning_rates']:
            axes[1, 0].plot(self.training_history['learning_rates'])
            axes[1, 0].set_title('Learning Rate Schedule')
            axes[1, 0].set_xlabel('Step')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].grid(True)
        
        # Loss difference plot
        loss_diff = np.array(self.training_history['val_loss']) - np.array(self.training_history['train_loss'])
        axes[1, 1].plot(loss_diff)
        axes[1, 1].set_title('Validation - Training Loss (Overfitting Indicator)')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss Difference')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training plots saved to {save_path}")
        
        plt.show()

def main():
    """Main function to demonstrate advanced fine-tuning"""
    # Configuration
    config = TrainingConfig(
        model_name="albert-base-v2",
        max_length=128,
        batch_size=16,
        learning_rate=2e-5,
        num_epochs=15,
        warmup_ratio=0.1,
        weight_decay=0.01,
        dropout_rate=0.1,
        label_smoothing=0.1,
        gradient_clipping=1.0,
        scheduler_type="cosine",
        use_focal_loss=True,
        focal_alpha=0.25,
        focal_gamma=2.0,
        use_mixup=True,
        mixup_alpha=0.2,
        use_class_weights=True,
        early_stopping_patience=3,
        save_best_model=True
    )
    
    # Initialize fine-tuner
    finetuner = AdvancedTransformerFinetuner(config)
    
    # Load training data (you'll need to provide your dataset)
    # For demonstration, we'll create a simple dataset
    sample_data = [
        {"text": "Hello, I need help with my order", "intent": "help_request"},
        {"text": "Hi there, can you assist me?", "intent": "help_request"},
        {"text": "I want to cancel my order", "intent": "cancel_order"},
        {"text": "Please cancel my purchase", "intent": "cancel_order"},
        {"text": "Track my delivery", "intent": "track_order"},
        {"text": "Where is my package?", "intent": "track_order"},
        {"text": "I need a refund", "intent": "refund_request"},
        {"text": "Return my money please", "intent": "refund_request"},
        {"text": "Good morning", "intent": "greeting"},
        {"text": "Hello there", "intent": "greeting"}
    ]
    
    # Save sample data
    with open('sample_training_data.json', 'w') as f:
        json.dump(sample_data, f, indent=2)
    
    # Load data
    texts, labels, id_to_intent = finetuner.load_training_data('sample_training_data.json')
    
    # Split data (simple split for demonstration)
    split_idx = int(0.8 * len(texts))
    train_texts, val_texts = texts[:split_idx], texts[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]
    
    logger.info(f"Training samples: {len(train_texts)}")
    logger.info(f"Validation samples: {len(val_texts)}")
    logger.info(f"Number of intents: {len(id_to_intent)}")
    
    # Train model
    model, history = finetuner.train(
        train_texts, train_labels, val_texts, val_labels, id_to_intent
    )
    
    # Plot training history
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    finetuner.plot_training_history(f"advanced_training_history_{timestamp}.png")
    
    # Save training history
    with open(f'advanced_training_history_{timestamp}.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    logger.info("Advanced fine-tuning completed successfully!")
    
    return model, history, id_to_intent

if __name__ == "__main__":
    model, history, id_to_intent = main()