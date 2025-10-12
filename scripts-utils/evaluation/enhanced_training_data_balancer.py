import os
import sys
import json
import random
from typing import Dict, List, Any, Tuple
from collections import defaultdict, Counter
import numpy as np
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.intent_mapper import IntentMapper
from evaluation.benchmark_intents import ESTABLISHED_INTENTS

class EnhancedTrainingDataBalancer:
    """
    Enhanced Training Data Generator with Class Balancing
    
    Addresses the severe class imbalance identified in evaluation:
    - Information Request: 99.4% recall (over-predicting)
    - Technical Support: 4.6% recall (under-predicting)
    - Complaint & Emergency: 0% recall (completely missing)
    
    Features:
    1. Class-weighted sampling
    2. Synthetic data generation for under-represented classes
    3. Data augmentation techniques
    4. Domain-specific pattern enhancement
    5. Balanced dataset creation
    """
    
    def __init__(self):
        self.intent_mapper = IntentMapper()
        
        # Class weights based on evaluation results
        # Higher weights = more training examples needed
        self.class_weights = {
            'information_request': 0.3,  # Reduce over-representation
            'technical_support': 2.5,   # Boost severely under-represented
            'complaint': 4.0,           # Critical missing class
            'emergency': 5.0,           # Highest priority missing class
            'agent_availability': 1.5,  # Moderate boost
            'appointment_booking': 1.2, # Slight boost
            'message_taking': 1.0,      # Baseline
            'transfer_request': 1.3,    # Slight boost
            'greeting': 0.8,            # Slight reduction
            'goodbye': 0.8              # Slight reduction
        }
        
        # Enhanced training templates for under-represented classes
        self.enhanced_templates = {
            'technical_support': [
                "My {item} is not working properly",
                "I'm having trouble with my {item}",
                "There's an error with my {item}",
                "My {item} keeps failing",
                "I can't access my {item}",
                "My {item} is broken",
                "The {item} system is down",
                "I'm getting an error message about {item}",
                "My {item} was declined",
                "The {item} transaction failed",
                "I can't log into my {item}",
                "My {item} app crashed",
                "The {item} website isn't loading",
                "I'm locked out of my {item}",
                "My {item} PIN isn't working"
            ],
            'complaint': [
                "I'm very disappointed with {service}",
                "This is unacceptable service from {department}",
                "I want to file a complaint about {issue}",
                "I'm frustrated with {problem}",
                "This is terrible customer service",
                "I'm upset about {situation}",
                "I demand to speak to a manager about {issue}",
                "This is the worst experience I've had",
                "I'm angry about {problem}",
                "Your {service} is awful",
                "I want to escalate this issue",
                "This is completely unacceptable",
                "I'm fed up with {problem}",
                "I want a refund for {service}",
                "This service is horrible"
            ],
            'emergency': [
                "This is an emergency",
                "I need immediate help",
                "This is urgent",
                "Someone stole my {item}",
                "My {item} was stolen",
                "I lost my {item}",
                "There's fraud on my account",
                "Unauthorized transactions on my account",
                "I need help right now",
                "This can't wait",
                "Critical issue with my account",
                "Emergency assistance needed",
                "Immediate attention required",
                "Priority help needed",
                "Crisis situation"
            ]
        }
        
        # Domain-specific substitutions
        self.domain_substitutions = {
            'banking': {
                'item': ['card', 'account', 'debit card', 'credit card', 'ATM card', 'online banking', 'mobile app'],
                'service': ['banking service', 'customer service', 'account management', 'card services'],
                'department': ['billing department', 'customer service', 'technical support', 'fraud department'],
                'issue': ['fees', 'charges', 'transaction', 'balance', 'statement'],
                'problem': ['high fees', 'wrong charges', 'missing transaction', 'incorrect balance'],
                'situation': ['fee charges', 'account closure', 'service denial', 'long wait times']
            }
        }
        
        # Data augmentation techniques
        self.augmentation_techniques = {
            'synonym_replacement': True,
            'random_insertion': True,
            'random_swap': True,
            'random_deletion': False  # Keep false to maintain meaning
        }
    
    def generate_balanced_training_data(self, target_samples_per_class: int = 500) -> Dict[str, Any]:
        """
        Generate balanced training dataset with enhanced examples for under-represented classes
        """
        print("🎯 Generating balanced training data...")
        
        balanced_data = defaultdict(list)
        generation_stats = defaultdict(int)
        
        # Generate samples for each intent based on class weights
        for intent, weight in self.class_weights.items():
            target_count = int(target_samples_per_class * weight)
            print(f"📊 Generating {target_count} samples for '{intent}' (weight: {weight})")
            
            if intent in self.enhanced_templates:
                # Use enhanced templates for under-represented classes
                samples = self._generate_enhanced_samples(intent, target_count)
            else:
                # Use standard generation for well-represented classes
                samples = self._generate_standard_samples(intent, target_count)
            
            balanced_data[intent].extend(samples)
            generation_stats[intent] = len(samples)
        
        # Apply data augmentation
        augmented_data = self._apply_data_augmentation(balanced_data)
        
        # Create final dataset structure
        training_dataset = {
            'metadata': {
                'generation_date': datetime.now().isoformat(),
                'total_samples': sum(len(samples) for samples in augmented_data.values()),
                'class_distribution': {intent: len(samples) for intent, samples in augmented_data.items()},
                'class_weights_used': self.class_weights,
                'target_samples_per_class': target_samples_per_class,
                'augmentation_applied': True
            },
            'training_data': []
        }
        
        # Convert to training format
        for intent, samples in augmented_data.items():
            for sample in samples:
                training_dataset['training_data'].append({
                    'text': sample,
                    'intent': intent,
                    'confidence': 1.0,  # High confidence for training data
                    'source': 'enhanced_generator'
                })
        
        # Shuffle the training data
        random.shuffle(training_dataset['training_data'])
        
        print(f"✅ Generated {training_dataset['metadata']['total_samples']} balanced training samples")
        return training_dataset
    
    def _generate_enhanced_samples(self, intent: str, target_count: int) -> List[str]:
        """
        Generate enhanced samples for under-represented classes using templates
        """
        samples = []
        templates = self.enhanced_templates[intent]
        
        for i in range(target_count):
            template = random.choice(templates)
            
            # Apply domain-specific substitutions
            sample = self._apply_substitutions(template, 'banking')
            
            # Add variations
            sample = self._add_natural_variations(sample)
            
            samples.append(sample)
        
        return samples
    
    def _generate_standard_samples(self, intent: str, target_count: int) -> List[str]:
        """
        Generate standard samples for well-represented classes
        """
        # Use existing patterns from ESTABLISHED_INTENTS
        intent_data = ESTABLISHED_INTENTS.get(intent, {})
        base_patterns = intent_data.get('examples', [f"I need help with {intent}"])
        
        # Ensure we have patterns to work with
        if not base_patterns:
            base_patterns = [f"I need help with {intent}"]
        
        samples = []
        
        for i in range(target_count):
            base_pattern = random.choice(base_patterns)
            sample = self._add_natural_variations(base_pattern)
            samples.append(sample)
        
        return samples
    
    def _apply_substitutions(self, template: str, domain: str) -> str:
        """
        Apply domain-specific substitutions to templates
        """
        result = template
        substitutions = self.domain_substitutions.get(domain, {})
        
        for placeholder, options in substitutions.items():
            if f'{{{placeholder}}}' in result:
                replacement = random.choice(options)
                result = result.replace(f'{{{placeholder}}}', replacement)
        
        return result
    
    def _add_natural_variations(self, text: str) -> str:
        """
        Add natural language variations to make samples more diverse
        """
        variations = [
            # Politeness variations
            lambda t: f"Please help me, {t.lower()}",
            lambda t: f"Could you help? {t}",
            lambda t: f"I need assistance. {t}",
            lambda t: f"Hi, {t.lower()}",
            
            # Urgency variations
            lambda t: f"{t} Please help ASAP",
            lambda t: f"Urgent: {t.lower()}",
            lambda t: f"{t} This is important",
            
            # Casual variations
            lambda t: f"Hey, {t.lower()}",
            lambda t: f"{t} Thanks",
            lambda t: f"Um, {t.lower()}",
            
            # No variation (keep original)
            lambda t: t
        ]
        
        # Apply random variation (30% chance)
        if random.random() < 0.3:
            variation = random.choice(variations)
            return variation(text)
        
        return text
    
    def _apply_data_augmentation(self, data: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """
        Apply data augmentation techniques to increase diversity
        """
        augmented_data = defaultdict(list)
        
        for intent, samples in data.items():
            augmented_samples = samples.copy()
            
            # Apply augmentation to 20% of samples
            augmentation_count = int(len(samples) * 0.2)
            samples_to_augment = random.sample(samples, min(augmentation_count, len(samples)))
            
            for sample in samples_to_augment:
                # Synonym replacement (simple version)
                if self.augmentation_techniques['synonym_replacement']:
                    augmented = self._synonym_replacement(sample)
                    if augmented != sample:
                        augmented_samples.append(augmented)
                
                # Random word insertion
                if self.augmentation_techniques['random_insertion']:
                    augmented = self._random_insertion(sample)
                    if augmented != sample:
                        augmented_samples.append(augmented)
            
            augmented_data[intent] = augmented_samples
        
        return augmented_data
    
    def _synonym_replacement(self, text: str) -> str:
        """
        Simple synonym replacement for data augmentation
        """
        synonyms = {
            'help': ['assist', 'support', 'aid'],
            'problem': ['issue', 'trouble', 'difficulty'],
            'need': ['require', 'want', 'must have'],
            'please': ['kindly', 'could you'],
            'urgent': ['immediate', 'critical', 'priority'],
            'broken': ['not working', 'failed', 'damaged'],
            'error': ['mistake', 'fault', 'bug']
        }
        
        words = text.split()
        for i, word in enumerate(words):
            word_lower = word.lower().strip('.,!?')
            if word_lower in synonyms and random.random() < 0.3:
                replacement = random.choice(synonyms[word_lower])
                words[i] = word.replace(word_lower, replacement)
        
        return ' '.join(words)
    
    def _random_insertion(self, text: str) -> str:
        """
        Random insertion of common words
        """
        insertion_words = ['please', 'really', 'very', 'quite', 'actually', 'definitely']
        
        if random.random() < 0.2:  # 20% chance
            words = text.split()
            if len(words) > 2:
                insert_pos = random.randint(1, len(words) - 1)
                insert_word = random.choice(insertion_words)
                words.insert(insert_pos, insert_word)
                return ' '.join(words)
        
        return text
    
    def analyze_class_distribution(self, dataset: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze the class distribution of the generated dataset
        """
        distribution = Counter()
        for item in dataset['training_data']:
            distribution[item['intent']] += 1
        
        total_samples = sum(distribution.values())
        
        analysis = {
            'total_samples': total_samples,
            'class_counts': dict(distribution),
            'class_percentages': {intent: (count / total_samples) * 100 
                                for intent, count in distribution.items()},
            'balance_score': self._calculate_balance_score(distribution),
            'recommendations': self._generate_balance_recommendations(distribution)
        }
        
        return analysis
    
    def _calculate_balance_score(self, distribution: Counter) -> float:
        """
        Calculate balance score (0-1, where 1 is perfectly balanced)
        """
        counts = list(distribution.values())
        if not counts:
            return 0.0
        
        mean_count = np.mean(counts)
        std_count = np.std(counts)
        
        # Balance score based on coefficient of variation
        cv = std_count / mean_count if mean_count > 0 else float('inf')
        balance_score = max(0, 1 - cv)
        
        return round(balance_score, 3)
    
    def _generate_balance_recommendations(self, distribution: Counter) -> List[str]:
        """
        Generate recommendations for improving class balance
        """
        recommendations = []
        counts = list(distribution.values())
        
        if not counts:
            return ["No data to analyze"]
        
        mean_count = np.mean(counts)
        
        for intent, count in distribution.items():
            ratio = count / mean_count
            
            if ratio < 0.5:
                recommendations.append(f"Increase samples for '{intent}' (currently {ratio:.1%} of average)")
            elif ratio > 2.0:
                recommendations.append(f"Consider reducing samples for '{intent}' (currently {ratio:.1%} of average)")
        
        if not recommendations:
            recommendations.append("Class distribution is well balanced")
        
        return recommendations
    
    def save_balanced_dataset(self, dataset: Dict[str, Any], filename: str = None) -> str:
        """
        Save the balanced dataset to file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"enhanced_balanced_training_data_{timestamp}.json"
        
        filepath = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results', filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Balanced dataset saved to: {filepath}")
        return filepath

def main():
    """
    Main function to generate and analyze balanced training data
    """
    print("🚀 Starting Enhanced Training Data Balancing...")
    
    # Initialize balancer
    balancer = EnhancedTrainingDataBalancer()
    
    # Generate balanced dataset
    balanced_dataset = balancer.generate_balanced_training_data(target_samples_per_class=500)
    
    # Analyze distribution
    analysis = balancer.analyze_class_distribution(balanced_dataset)
    
    print("\n📊 Class Distribution Analysis:")
    print(f"Total samples: {analysis['total_samples']}")
    print(f"Balance score: {analysis['balance_score']:.3f}")
    
    print("\n📈 Class Percentages:")
    for intent, percentage in analysis['class_percentages'].items():
        print(f"  {intent}: {percentage:.1f}%")
    
    print("\n💡 Recommendations:")
    for rec in analysis['recommendations']:
        print(f"  • {rec}")
    
    # Save dataset
    filepath = balancer.save_balanced_dataset(balanced_dataset)
    
    print(f"\n✅ Enhanced training data balancing complete!")
    print(f"📁 Dataset saved to: {filepath}")
    
    return balanced_dataset, analysis

if __name__ == "__main__":
    main()