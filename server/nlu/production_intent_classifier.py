import os
import sys
import json
import re
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from collections import defaultdict
import time

# Add evaluation directory to path for imports
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'evaluation'))

from evaluation.intent_mapper import IntentMapper
from evaluation.improved_classifiers import ImprovedRuleBasedClassifier, HybridNLUClassifier, LLMIntentClassifier, EnsembleClassifier
from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier

class ProductionIntentClassifier:
    """
    Production-Ready Intent Classification System
    
    Advanced NLU system with:
    - Multi-model ensemble optimization
    - Domain-specific knowledge injection
    - Confidence calibration and uncertainty quantification
    - Intelligent fallback mechanisms
    - Real-time performance monitoring
    
    Research Contributions:
    1. Hybrid multi-provider LLM orchestration
    2. Domain-adaptive confidence calibration
    3. Production-optimized ensemble weighting
    4. Uncertainty-aware intent classification
    """
    
    def __init__(self):
        # Initialize core classifiers
        self.rule_based = ImprovedRuleBasedClassifier()
        self.llm_classifier = LLMIntentClassifier()
        self.intent_mapper = IntentMapper()
        
        # Performance monitoring
        self.performance_metrics = {
            'total_predictions': 0,
            'high_confidence_predictions': 0,
            'average_confidence': 0.0,
            'average_processing_time': 0.0,
            'domain_distribution': defaultdict(int)
        }
        
        # Domain-specific knowledge base (extensible to other domains)
        self.domain_knowledge = {
            "banking": {
                "card_operations": {
                    "keywords": ["card", "debit", "credit", "atm", "pin", "chip", "contactless"],
                    "intent_mapping": {
                        "blocked": "technical_support",
                        "declined": "technical_support", 
                        "lost": "emergency",
                        "stolen": "emergency",
                        "damaged": "technical_support"
                    },
                    "confidence_boost": 0.15
                },
                "account_operations": {
                    "keywords": ["balance", "statement", "transaction", "deposit", "withdrawal"],
                    "intent_mapping": {
                        "check": "information_request",
                        "view": "information_request",
                        "history": "information_request"
                    },
                    "confidence_boost": 0.12
                },
                "transfer_operations": {
                    "keywords": ["transfer", "send", "move", "payment", "wire"],
                    "intent_mapping": {
                        "money": "transaction_request",
                        "funds": "transaction_request",
                        "pay": "transaction_request"
                    },
                    "confidence_boost": 0.18
                }
            }
        }
        
        # Confidence calibration parameters (learned from evaluation data)
        self.confidence_calibration = {
            'rule_based_weight': 0.45,
            'llm_weight': 0.55,
            'consensus_bonus': 0.10,
            'domain_boost_multiplier': 1.2,
            'uncertainty_threshold': 0.3
        }
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """
        Main classification method with uncertainty quantification
        """
        start_time = time.time()
        
        # Get base predictions from multiple models
        base_predictions = self._get_optimized_predictions(text)
        
        # Apply domain-specific enhancements
        enhanced_predictions = self._apply_domain_knowledge(text, base_predictions)
        
        # Create production ensemble with uncertainty quantification
        final_result = self._create_production_ensemble_with_uncertainty(enhanced_predictions)
        
        # Add performance metrics
        processing_time = (time.time() - start_time) * 1000
        final_result['processing_time_ms'] = round(processing_time, 2)
        final_result['method'] = 'production_intent_classifier'
        
        # Update performance monitoring
        self._update_performance_metrics(final_result, processing_time)
        
        return final_result
    
    def _get_optimized_predictions(self, text: str) -> Dict[str, Dict[str, Any]]:
        """
        Get predictions from multiple models with error handling
        """
        predictions = {}
        
        # Rule-based prediction
        try:
            rule_result = self.rule_based.classify_intent(text)
            predictions['rule_based'] = {
                'intent': rule_result.get('intent', 'unknown'),
                'confidence': rule_result.get('confidence', 0.0),
                'method': 'improved_rule_based',
                'success': True
            }
        except Exception as e:
            predictions['rule_based'] = {
                'intent': 'unknown',
                'confidence': 0.0,
                'method': 'improved_rule_based',
                'success': False,
                'error': str(e)
            }
        
        # LLM prediction
        try:
            llm_result = self.llm_classifier.classify_intent(text)
            predictions['llm'] = {
                'intent': llm_result.get('intent', 'unknown'),
                'confidence': llm_result.get('confidence', 0.0),
                'method': 'llm_intent_classifier',
                'success': True
            }
        except Exception as e:
            predictions['llm'] = {
                'intent': 'unknown',
                'confidence': 0.0,
                'method': 'llm_intent_classifier',
                'success': False,
                'error': str(e)
            }
        
        return predictions
    
    def _apply_domain_knowledge(self, text: str, predictions: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        Apply domain-specific knowledge to enhance predictions
        """
        domain_analysis = self._analyze_domain_context(text)
        
        for model_name, prediction in predictions.items():
            if not prediction['success']:
                continue
                
            # Apply domain boost if applicable
            if domain_analysis['domain_detected']:
                domain_boost = domain_analysis['confidence_boost']
                prediction['confidence'] = min(1.0, prediction['confidence'] + domain_boost)
                prediction['domain_boost'] = domain_boost
                prediction['domain_type'] = domain_analysis['domain_type']
                
                # Apply intent mapping if needed
                if domain_analysis['intent_mapping']:
                    mapped_intent = domain_analysis['intent_mapping'].get(prediction['intent'])
                    if mapped_intent:
                        prediction['original_intent'] = prediction['intent']
                        prediction['intent'] = mapped_intent
                        prediction['intent_mapped'] = True
        
        return predictions
    
    def _analyze_domain_context(self, text: str) -> Dict[str, Any]:
        """
        Analyze text for domain-specific context (extensible to multiple domains)
        """
        text_lower = text.lower()
        
        # Check banking domain (can be extended to other domains)
        for domain_name, domain_config in self.domain_knowledge.items():
            for operation_type, operation_config in domain_config.items():
                keyword_matches = sum(1 for keyword in operation_config['keywords'] 
                                    if keyword in text_lower)
                
                if keyword_matches > 0:
                    return {
                        'domain_detected': True,
                        'domain_name': domain_name,
                        'domain_type': operation_type,
                        'confidence_boost': operation_config['confidence_boost'] * 
                                          (keyword_matches / len(operation_config['keywords'])),
                        'intent_mapping': operation_config['intent_mapping'],
                        'keyword_matches': keyword_matches
                    }
        
        return {
            'domain_detected': False,
            'domain_name': None,
            'domain_type': None,
            'confidence_boost': 0.0,
            'intent_mapping': {},
            'keyword_matches': 0
        }
    
    def _create_production_ensemble_with_uncertainty(self, predictions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Create ensemble prediction with uncertainty quantification
        """
        successful_predictions = {k: v for k, v in predictions.items() if v['success']}
        
        if not successful_predictions:
            return {
                'intent': 'unknown',
                'confidence': 0.0,
                'confidence_level': 'none',
                'uncertainty': 1.0,
                'method': 'production_ensemble_fallback',
                'successful_models': 0,
                'base_predictions': predictions
            }
        
        # Calculate weighted ensemble
        intent_scores = defaultdict(float)
        total_weight = 0
        confidence_values = []
        
        for model_name, prediction in successful_predictions.items():
            weight = self.confidence_calibration.get(f'{model_name}_weight', 0.5)
            intent = prediction['intent']
            confidence = prediction['confidence']
            
            intent_scores[intent] += confidence * weight
            total_weight += weight
            confidence_values.append(confidence)
        
        # Normalize scores
        if total_weight > 0:
            for intent in intent_scores:
                intent_scores[intent] /= total_weight
        
        # Get best intent
        best_intent = max(intent_scores.items(), key=lambda x: x[1])
        final_intent = best_intent[0]
        base_confidence = best_intent[1]
        
        # Apply consensus bonus
        consensus_count = sum(1 for pred in successful_predictions.values() 
                            if pred['intent'] == final_intent)
        if consensus_count > 1:
            consensus_bonus = self.confidence_calibration['consensus_bonus']
            base_confidence = min(1.0, base_confidence + consensus_bonus)
        else:
            consensus_bonus = 0.0
        
        # Calculate uncertainty (standard deviation of confidence values)
        uncertainty = np.std(confidence_values) if len(confidence_values) > 1 else 0.0
        
        # Determine confidence level with uncertainty consideration
        adjusted_confidence = base_confidence * (1 - uncertainty)
        
        if adjusted_confidence >= 0.7:
            confidence_level = 'high'
        elif adjusted_confidence >= 0.4:
            confidence_level = 'medium'
        else:
            confidence_level = 'low'
        
        return {
            'intent': final_intent,
            'confidence': round(base_confidence, 4),
            'uncertainty': round(uncertainty, 4),
            'adjusted_confidence': round(adjusted_confidence, 4),
            'confidence_level': confidence_level,
            'method': 'production_ensemble_with_uncertainty',
            'successful_models': len(successful_predictions),
            'consensus_bonus': consensus_bonus,
            'intent_scores': dict(intent_scores),
            'base_predictions': predictions
        }
    
    def _update_performance_metrics(self, result: Dict[str, Any], processing_time: float):
        """
        Update real-time performance monitoring
        """
        self.performance_metrics['total_predictions'] += 1
        
        if result['confidence_level'] == 'high':
            self.performance_metrics['high_confidence_predictions'] += 1
        
        # Update running averages
        total = self.performance_metrics['total_predictions']
        self.performance_metrics['average_confidence'] = (
            (self.performance_metrics['average_confidence'] * (total - 1) + result['confidence']) / total
        )
        self.performance_metrics['average_processing_time'] = (
            (self.performance_metrics['average_processing_time'] * (total - 1) + processing_time) / total
        )
        
        # Track domain distribution
        if 'domain_type' in result.get('base_predictions', {}).get('rule_based', {}):
            domain_type = result['base_predictions']['rule_based']['domain_type']
            self.performance_metrics['domain_distribution'][domain_type] += 1
    
    def get_performance_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive performance report
        """
        total = self.performance_metrics['total_predictions']
        if total == 0:
            return {'status': 'No predictions made yet'}
        
        high_confidence_rate = (self.performance_metrics['high_confidence_predictions'] / total) * 100
        
        return {
            'total_predictions': total,
            'high_confidence_rate': round(high_confidence_rate, 2),
            'average_confidence': round(self.performance_metrics['average_confidence'], 4),
            'average_processing_time_ms': round(self.performance_metrics['average_processing_time'], 2),
            'domain_distribution': dict(self.performance_metrics['domain_distribution']),
            'system_status': 'operational'
        }
    
    def classify_intent_and_extract_entities(self, text: str) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
        """
        Classify intent and extract entities (for compatibility)
        """
        intent_result = self.classify_intent(text)
        entities = self._extract_domain_entities(text)
        return intent_result, entities
    
    def _extract_domain_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract domain-specific entities
        """
        entities = defaultdict(list)
        text_lower = text.lower()
        
        # Banking entities (extensible)
        banking_entities = {
            'card_types': ['debit', 'credit', 'prepaid'],
            'account_types': ['checking', 'savings', 'business'],
            'transaction_types': ['deposit', 'withdrawal', 'transfer', 'payment'],
            'amounts': re.findall(r'\$?\d+(?:\.\d{2})?', text),
            'dates': re.findall(r'\b(?:today|yesterday|tomorrow|\d{1,2}/\d{1,2}/\d{2,4})\b', text_lower)
        }
        
        for entity_type, patterns in banking_entities.items():
            if entity_type in ['amounts', 'dates']:
                entities[entity_type] = patterns
            else:
                for pattern in patterns:
                    if pattern in text_lower:
                        entities[entity_type].append(pattern)
        
        return dict(entities)

# Factory function for easy integration
def create_production_classifier() -> ProductionIntentClassifier:
    """
    Factory function to create production-ready intent classifier
    """
    return ProductionIntentClassifier()

# Backward compatibility alias
Phase1ProductionClassifier = ProductionIntentClassifier