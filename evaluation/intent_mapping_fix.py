#!/usr/bin/env python3
"""
Intent Mapping Fix for Strategy 1

This module fixes the critical intent label mismatch between:
1. Benchmark intents (used in training data)
2. EnhancedIntentClassifier intents (used in the actual classifier)

The mismatch was causing the Enhanced NLU classifier to fail completely.
"""

import json
import os
from typing import Dict, List, Any, Tuple
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Intent mapping between benchmark intents and EnhancedIntentClassifier intents
INTENT_MAPPING = {
    # Benchmark Intent -> EnhancedIntentClassifier Intent
    "greeting": "greeting",
    "goodbye": "goodbye", 
    "agent_availability": "speak_to_agent",
    "appointment_booking": "appointment",
    "message_taking": "leave_message",
    "information_request": "general_inquiry",
    "complaint": "complaint",
    "transfer_request": "speak_to_agent",  # Maps to speak_to_agent as it's about getting connected
    "emergency": "other_request",  # Enhanced classifier doesn't have emergency, map to other_request
    "technical_support": "product_inquiry",  # Maps to product_inquiry as closest match
    "thank_you": "thank_you",
    "confirm": "confirm",
    "deny": "deny",
    "pricing": "pricing",
    "location": "location"
}

# Reverse mapping for converting classifier outputs back to benchmark format
REVERSE_INTENT_MAPPING = {
    "greeting": "greeting",
    "goodbye": "goodbye",
    "speak_to_agent": "agent_availability",  # Primary mapping
    "appointment": "appointment_booking",
    "leave_message": "message_taking",
    "general_inquiry": "information_request",
    "complaint": "complaint",
    "other_request": "emergency",  # Assume other_request is emergency for now
    "product_inquiry": "technical_support",  # Primary mapping
    "thank_you": "thank_you",
    "confirm": "confirm",
    "deny": "deny",
    "pricing": "pricing",
    "location": "location",
    "ask_hours": "information_request"  # Map ask_hours to information_request
}

# Enhanced classifier intents that exist
ENHANCED_CLASSIFIER_INTENTS = [
    "greeting", "goodbye", "speak_to_agent", "appointment", "leave_message",
    "general_inquiry", "complaint", "other_request", "product_inquiry",
    "thank_you", "confirm", "deny", "pricing", "location", "ask_hours"
]

# Benchmark intents that exist
BENCHMARK_INTENTS = [
    "greeting", "goodbye", "agent_availability", "appointment_booking", "message_taking",
    "information_request", "complaint", "transfer_request", "emergency", "technical_support"
]

class IntentMappingFixer:
    """Fixes intent mapping issues between benchmark and classifier intents."""
    
    def __init__(self):
        self.mapping = INTENT_MAPPING
        self.reverse_mapping = REVERSE_INTENT_MAPPING
        
    def map_benchmark_to_classifier(self, benchmark_intent: str) -> str:
        """Map benchmark intent to classifier intent."""
        mapped = self.mapping.get(benchmark_intent, "other_request")
        logger.debug(f"Mapped benchmark intent '{benchmark_intent}' -> '{mapped}'")
        return mapped
    
    def map_classifier_to_benchmark(self, classifier_intent: str) -> str:
        """Map classifier intent back to benchmark intent."""
        mapped = self.reverse_mapping.get(classifier_intent, "information_request")
        logger.debug(f"Mapped classifier intent '{classifier_intent}' -> '{mapped}'")
        return mapped
    
    def fix_training_data(self, training_data_path: str, output_path: str) -> Dict[str, Any]:
        """Fix training data by mapping benchmark intents to classifier intents."""
        logger.info(f"Loading training data from: {training_data_path}")
        
        with open(training_data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle different data structures
        if isinstance(data, dict) and 'training_data' in data:
            # New format with metadata
            training_samples = data['training_data']
            metadata = data.get('metadata', {})
        elif isinstance(data, list):
            # Old format - direct list
            training_samples = data
            metadata = {}
        else:
            raise ValueError(f"Unexpected data format in {training_data_path}")
        
        fixed_samples = []
        mapping_stats = {}
        
        for item in training_samples:
            original_intent = item.get('intent')
            mapped_intent = self.map_benchmark_to_classifier(original_intent)
            
            # Update the intent
            fixed_item = item.copy()
            fixed_item['intent'] = mapped_intent
            fixed_item['original_intent'] = original_intent  # Keep track of original
            
            fixed_samples.append(fixed_item)
            
            # Track mapping statistics
            if original_intent not in mapping_stats:
                mapping_stats[original_intent] = {'count': 0, 'mapped_to': mapped_intent}
            mapping_stats[original_intent]['count'] += 1
        
        # Create fixed data structure
        fixed_data = {
            'metadata': {
                **metadata,
                'intent_mapping_applied': True,
                'mapping_timestamp': datetime.now().isoformat(),
                'original_file': training_data_path,
                'total_samples': len(fixed_samples)
            },
            'training_data': fixed_samples
        }
        
        # Save fixed data
        logger.info(f"Saving fixed training data to: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(fixed_data, f, indent=2, ensure_ascii=False)
        
        # Create mapping report
        report = {
            'timestamp': datetime.now().isoformat(),
            'original_file': training_data_path,
            'fixed_file': output_path,
            'total_samples': len(fixed_samples),
            'mapping_statistics': mapping_stats,
            'intent_mapping_used': self.mapping,
            'summary': {
                'benchmark_intents_found': list(mapping_stats.keys()),
                'classifier_intents_mapped_to': list(set(item['mapped_to'] for item in mapping_stats.values())),
                'unmapped_intents': [intent for intent in BENCHMARK_INTENTS if intent not in mapping_stats]
            }
        }
        
        return report
    
    def create_class_weight_mapping(self, original_weights: Dict[str, float]) -> Dict[str, float]:
        """Convert class weights from benchmark intents to classifier intents."""
        mapped_weights = {}
        
        for benchmark_intent, weight in original_weights.items():
            classifier_intent = self.map_benchmark_to_classifier(benchmark_intent)
            
            # If multiple benchmark intents map to the same classifier intent,
            # use the average weight
            if classifier_intent in mapped_weights:
                mapped_weights[classifier_intent] = (mapped_weights[classifier_intent] + weight) / 2
            else:
                mapped_weights[classifier_intent] = weight
        
        # Ensure all classifier intents have weights
        for intent in ENHANCED_CLASSIFIER_INTENTS:
            if intent not in mapped_weights:
                mapped_weights[intent] = 1.0  # Default weight
        
        logger.info(f"Mapped class weights: {mapped_weights}")
        return mapped_weights
    
    def validate_mapping(self) -> Dict[str, Any]:
        """Validate the intent mapping configuration."""
        validation_report = {
            'timestamp': datetime.now().isoformat(),
            'mapping_coverage': {},
            'reverse_mapping_coverage': {},
            'issues': []
        }
        
        # Check forward mapping coverage
        unmapped_benchmark = [intent for intent in BENCHMARK_INTENTS if intent not in self.mapping]
        validation_report['mapping_coverage'] = {
            'total_benchmark_intents': len(BENCHMARK_INTENTS),
            'mapped_intents': len(BENCHMARK_INTENTS) - len(unmapped_benchmark),
            'unmapped_intents': unmapped_benchmark,
            'coverage_percentage': ((len(BENCHMARK_INTENTS) - len(unmapped_benchmark)) / len(BENCHMARK_INTENTS)) * 100
        }
        
        # Check reverse mapping coverage
        unmapped_classifier = [intent for intent in ENHANCED_CLASSIFIER_INTENTS if intent not in self.reverse_mapping]
        validation_report['reverse_mapping_coverage'] = {
            'total_classifier_intents': len(ENHANCED_CLASSIFIER_INTENTS),
            'mapped_intents': len(ENHANCED_CLASSIFIER_INTENTS) - len(unmapped_classifier),
            'unmapped_intents': unmapped_classifier,
            'coverage_percentage': ((len(ENHANCED_CLASSIFIER_INTENTS) - len(unmapped_classifier)) / len(ENHANCED_CLASSIFIER_INTENTS)) * 100
        }
        
        # Check for issues
        if unmapped_benchmark:
            validation_report['issues'].append(f"Unmapped benchmark intents: {unmapped_benchmark}")
        
        if unmapped_classifier:
            validation_report['issues'].append(f"Unmapped classifier intents: {unmapped_classifier}")
        
        # Check for circular mappings
        for bench_intent, class_intent in self.mapping.items():
            reverse_mapped = self.reverse_mapping.get(class_intent)
            if reverse_mapped != bench_intent:
                validation_report['issues'].append(
                    f"Mapping inconsistency: {bench_intent} -> {class_intent} -> {reverse_mapped}"
                )
        
        return validation_report

def main():
    """Main function to fix intent mapping issues."""
    logger.info("Starting Intent Mapping Fix for Strategy 1")
    
    # Initialize the fixer
    fixer = IntentMappingFixer()
    
    # Validate mapping first
    logger.info("Validating intent mapping configuration...")
    validation_report = fixer.validate_mapping()
    
    # Save validation report
    results_dir = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results')
    os.makedirs(results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    validation_path = os.path.join(results_dir, f'intent_mapping_validation_{timestamp}.json')
    
    with open(validation_path, 'w', encoding='utf-8') as f:
        json.dump(validation_report, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Validation report saved to: {validation_path}")
    
    # Print validation summary
    print("\n=== Intent Mapping Validation Summary ===")
    print(f"Benchmark Intent Coverage: {validation_report['mapping_coverage']['coverage_percentage']:.1f}%")
    print(f"Classifier Intent Coverage: {validation_report['reverse_mapping_coverage']['coverage_percentage']:.1f}%")
    
    if validation_report['issues']:
        print("\nIssues Found:")
        for issue in validation_report['issues']:
            print(f"  - {issue}")
    else:
        print("\nNo mapping issues found!")
    
    # Look for the most recent training data file
    training_files = []
    for file in os.listdir(results_dir):
        if file.startswith('enhanced_balanced_training_data_') and file.endswith('.json'):
            training_files.append(os.path.join(results_dir, file))
    
    if training_files:
        # Use the most recent training data file
        latest_training_file = max(training_files, key=os.path.getmtime)
        logger.info(f"Found training data file: {latest_training_file}")
        
        # Fix the training data
        fixed_training_path = os.path.join(results_dir, f'fixed_training_data_{timestamp}.json')
        mapping_report = fixer.fix_training_data(latest_training_file, fixed_training_path)
        
        # Save mapping report
        mapping_report_path = os.path.join(results_dir, f'intent_mapping_report_{timestamp}.json')
        with open(mapping_report_path, 'w', encoding='utf-8') as f:
            json.dump(mapping_report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Mapping report saved to: {mapping_report_path}")
        
        print(f"\n=== Training Data Fix Summary ===")
        print(f"Original file: {latest_training_file}")
        print(f"Fixed file: {fixed_training_path}")
        print(f"Total samples: {mapping_report['total_samples']}")
        print(f"Intents mapped: {len(mapping_report['mapping_statistics'])}")
        
        return {
            'validation_report': validation_report,
            'mapping_report': mapping_report,
            'fixed_training_data_path': fixed_training_path
        }
    else:
        logger.warning("No training data files found to fix")
        return {'validation_report': validation_report}

if __name__ == "__main__":
    results = main()
    print("\nIntent mapping fix completed successfully!")