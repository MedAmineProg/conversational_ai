import os
import json
import logging
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, deque
from datetime import datetime, timedelta
import pickle
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class WeightingStrategy(Enum):
    """Available ensemble weighting strategies"""
    STATIC = "static"  # Fixed weights
    DYNAMIC = "dynamic"  # Confidence-based dynamic weights
    PERFORMANCE_BASED = "performance_based"  # Historical accuracy-based weights
    UNCERTAINTY_AWARE = "uncertainty_aware"  # Uncertainty and variance-based weights
    CONTEXT_AWARE = "context_aware"  # Input characteristics-based weights
    ADAPTIVE = "adaptive"  # Combination of all strategies

@dataclass
class ModelPrediction:
    """Structured prediction from a model"""
    intent: str
    confidence: float
    model_name: str
    processing_time: float = 0.0
    entities: Dict[str, Any] = None
    metadata: Dict[str, Any] = None

@dataclass
class PerformanceMetrics:
    """Performance tracking for a model"""
    accuracy: float = 0.0
    avg_confidence: float = 0.0
    response_time: float = 0.0
    success_rate: float = 1.0
    prediction_count: int = 0
    last_updated: datetime = None

class EnhancedEnsembleWeighting:
    """
    Enhanced Ensemble Weighting System for Intent Classification
    
    Implements multiple sophisticated weighting strategies:
    1. Dynamic Weighting: Adapts weights based on real-time confidence scores
    2. Performance-Based: Uses historical accuracy to adjust model weights
    3. Uncertainty-Aware: Considers prediction variance and uncertainty
    4. Context-Aware: Adjusts weights based on input characteristics
    5. Adaptive: Intelligently combines all strategies
    
    Research Contributions:
    - Novel multi-strategy ensemble weighting framework
    - Real-time performance adaptation
    - Uncertainty quantification for ensemble decisions
    - Context-sensitive model selection
    """
    
    def __init__(self, strategy: WeightingStrategy = WeightingStrategy.ADAPTIVE):
        self.strategy = strategy
        self.performance_history = defaultdict(lambda: deque(maxlen=1000))
        self.model_metrics = defaultdict(PerformanceMetrics)
        self.context_patterns = defaultdict(float)
        
        # Base weights for different models
        self.base_weights = {
            'optimized': 0.4,      # 83.8% accuracy Random Forest
            'enhanced': 0.3,       # BART-based transformer
            'llm': 0.25,          # LLM-powered classifier
            'legacy': 0.05        # Keyword-based fallback
        }
        
        # Dynamic weighting parameters
        self.dynamic_params = {
            'confidence_threshold': 0.7,
            'confidence_boost_factor': 1.5,
            'low_confidence_penalty': 0.5,
            'consensus_bonus': 0.2
        }
        
        # Performance-based parameters
        self.performance_params = {
            'accuracy_weight': 0.4,
            'confidence_weight': 0.3,
            'speed_weight': 0.2,
            'reliability_weight': 0.1,
            'adaptation_rate': 0.1
        }
        
        # Uncertainty parameters
        self.uncertainty_params = {
            'variance_threshold': 0.3,
            'uncertainty_penalty': 0.8,
            'consensus_reward': 1.2
        }
        
        # Context-aware parameters
        self.context_params = {
            'text_length_factor': 0.1,
            'complexity_factor': 0.15,
            'domain_factor': 0.2
        }
        
        # Load historical performance if available
        self._load_performance_history()
        
        logger.info(f"Enhanced Ensemble Weighting initialized with strategy: {strategy.value}")
    
    def calculate_ensemble_weights(self, 
                                 predictions: List[ModelPrediction],
                                 text: str = "",
                                 context: Dict[str, Any] = None) -> Dict[str, float]:
        """
        Calculate optimal ensemble weights based on the selected strategy.
        
        Args:
            predictions: List of model predictions
            text: Input text for context analysis
            context: Additional context information
            
        Returns:
            Dictionary of model weights
        """
        if not predictions:
            return {}
        
        # Start with base weights
        weights = self.base_weights.copy()
        
        # Apply strategy-specific adjustments
        if self.strategy == WeightingStrategy.STATIC:
            weights = self._apply_static_weighting(predictions, weights)
        elif self.strategy == WeightingStrategy.DYNAMIC:
            weights = self._apply_dynamic_weighting(predictions, weights)
        elif self.strategy == WeightingStrategy.PERFORMANCE_BASED:
            weights = self._apply_performance_based_weighting(predictions, weights)
        elif self.strategy == WeightingStrategy.UNCERTAINTY_AWARE:
            weights = self._apply_uncertainty_aware_weighting(predictions, weights)
        elif self.strategy == WeightingStrategy.CONTEXT_AWARE:
            weights = self._apply_context_aware_weighting(predictions, weights, text, context)
        elif self.strategy == WeightingStrategy.ADAPTIVE:
            weights = self._apply_adaptive_weighting(predictions, weights, text, context)
        
        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v / total_weight for k, v in weights.items()}
        
        return weights
    
    def _apply_static_weighting(self, predictions: List[ModelPrediction], weights: Dict[str, float]) -> Dict[str, float]:
        """Apply static weighting (baseline approach)"""
        return weights
    
    def _apply_dynamic_weighting(self, predictions: List[ModelPrediction], weights: Dict[str, float]) -> Dict[str, float]:
        """
        Apply dynamic weighting based on confidence scores.
        Models with higher confidence get increased weights.
        """
        adjusted_weights = weights.copy()
        
        for pred in predictions:
            model_name = pred.model_name
            if model_name in adjusted_weights:
                # Boost weight for high confidence predictions
                if pred.confidence >= self.dynamic_params['confidence_threshold']:
                    boost = self.dynamic_params['confidence_boost_factor']
                    adjusted_weights[model_name] *= boost
                # Penalize low confidence predictions
                elif pred.confidence < 0.4:
                    penalty = self.dynamic_params['low_confidence_penalty']
                    adjusted_weights[model_name] *= penalty
        
        # Apply consensus bonus
        intent_counts = defaultdict(int)
        for pred in predictions:
            intent_counts[pred.intent] += 1
        
        max_consensus = max(intent_counts.values()) if intent_counts else 1
        if max_consensus > 1:
            consensus_bonus = self.dynamic_params['consensus_bonus']
            for pred in predictions:
                if intent_counts[pred.intent] == max_consensus:
                    model_name = pred.model_name
                    if model_name in adjusted_weights:
                        adjusted_weights[model_name] *= (1 + consensus_bonus)
        
        return adjusted_weights
    
    def _apply_performance_based_weighting(self, predictions: List[ModelPrediction], weights: Dict[str, float]) -> Dict[str, float]:
        """
        Apply performance-based weighting using historical accuracy.
        Models with better historical performance get higher weights.
        """
        adjusted_weights = weights.copy()
        
        for pred in predictions:
            model_name = pred.model_name
            if model_name in adjusted_weights and model_name in self.model_metrics:
                metrics = self.model_metrics[model_name]
                
                # Calculate performance score
                accuracy_score = metrics.accuracy * self.performance_params['accuracy_weight']
                confidence_score = metrics.avg_confidence * self.performance_params['confidence_weight']
                speed_score = (1.0 / max(metrics.response_time, 0.001)) * self.performance_params['speed_weight']
                reliability_score = metrics.success_rate * self.performance_params['reliability_weight']
                
                performance_score = accuracy_score + confidence_score + speed_score + reliability_score
                
                # Adjust weight based on performance
                adaptation_rate = self.performance_params['adaptation_rate']
                adjusted_weights[model_name] *= (1 + performance_score * adaptation_rate)
        
        return adjusted_weights
    
    def _apply_uncertainty_aware_weighting(self, predictions: List[ModelPrediction], weights: Dict[str, float]) -> Dict[str, float]:
        """
        Apply uncertainty-aware weighting based on prediction variance.
        Reduces weights for models with high uncertainty.
        """
        adjusted_weights = weights.copy()
        
        if len(predictions) < 2:
            return adjusted_weights
        
        # Calculate confidence variance
        confidences = [pred.confidence for pred in predictions]
        confidence_variance = np.var(confidences)
        
        # Calculate intent agreement
        intents = [pred.intent for pred in predictions]
        unique_intents = len(set(intents))
        agreement_ratio = 1.0 / unique_intents if unique_intents > 0 else 0.0
        
        # Apply uncertainty adjustments
        if confidence_variance > self.uncertainty_params['variance_threshold']:
            # High variance - apply penalty
            penalty = self.uncertainty_params['uncertainty_penalty']
            for pred in predictions:
                model_name = pred.model_name
                if model_name in adjusted_weights:
                    adjusted_weights[model_name] *= penalty
        
        # Reward consensus
        if agreement_ratio > 0.5:  # More than half agree
            reward = self.uncertainty_params['consensus_reward']
            for pred in predictions:
                model_name = pred.model_name
                if model_name in adjusted_weights:
                    adjusted_weights[model_name] *= reward
        
        return adjusted_weights
    
    def _apply_context_aware_weighting(self, predictions: List[ModelPrediction], 
                                     weights: Dict[str, float], 
                                     text: str, 
                                     context: Dict[str, Any]) -> Dict[str, float]:
        """
        Apply context-aware weighting based on input characteristics.
        Different models may perform better on different types of inputs.
        """
        adjusted_weights = weights.copy()
        
        if not text:
            return adjusted_weights
        
        # Analyze text characteristics
        text_length = len(text.split())
        text_complexity = self._calculate_text_complexity(text)
        domain_indicators = self._detect_domain_indicators(text)
        
        # Adjust weights based on characteristics
        for pred in predictions:
            model_name = pred.model_name
            if model_name in adjusted_weights:
                adjustment = 1.0
                
                # Length-based adjustments
                if text_length > 20:  # Long text - favor transformer models
                    if model_name in ['enhanced', 'llm']:
                        adjustment *= (1 + self.context_params['text_length_factor'])
                elif text_length < 5:  # Short text - favor rule-based
                    if model_name in ['legacy', 'optimized']:
                        adjustment *= (1 + self.context_params['text_length_factor'])
                
                # Complexity-based adjustments
                if text_complexity > 0.7:  # Complex text - favor LLM
                    if model_name == 'llm':
                        adjustment *= (1 + self.context_params['complexity_factor'])
                elif text_complexity < 0.3:  # Simple text - favor optimized
                    if model_name == 'optimized':
                        adjustment *= (1 + self.context_params['complexity_factor'])
                
                # Domain-based adjustments
                for domain, confidence in domain_indicators.items():
                    if confidence > 0.5:
                        # Adjust based on known domain performance
                        domain_adjustment = self._get_domain_model_preference(domain, model_name)
                        adjustment *= (1 + domain_adjustment * self.context_params['domain_factor'])
                
                adjusted_weights[model_name] *= adjustment
        
        return adjusted_weights
    
    def _apply_adaptive_weighting(self, predictions: List[ModelPrediction], 
                                weights: Dict[str, float], 
                                text: str, 
                                context: Dict[str, Any]) -> Dict[str, float]:
        """
        Apply adaptive weighting combining all strategies.
        Intelligently selects the best combination based on current conditions.
        """
        # Start with dynamic weighting as base
        weights = self._apply_dynamic_weighting(predictions, weights)
        
        # Add performance-based adjustments
        weights = self._apply_performance_based_weighting(predictions, weights)
        
        # Apply uncertainty considerations
        weights = self._apply_uncertainty_aware_weighting(predictions, weights)
        
        # Add context awareness
        weights = self._apply_context_aware_weighting(predictions, weights, text, context)
        
        return weights
    
    def update_performance_metrics(self, model_name: str, 
                                 prediction: ModelPrediction, 
                                 actual_intent: str = None,
                                 feedback_score: float = None):
        """
        Update performance metrics for a model based on prediction results.
        
        Args:
            model_name: Name of the model
            prediction: The prediction made by the model
            actual_intent: The actual intent (if known)
            feedback_score: User feedback score (0-1)
        """
        metrics = self.model_metrics[model_name]
        
        # Update prediction count
        metrics.prediction_count += 1
        
        # Update confidence tracking
        if metrics.avg_confidence == 0.0:
            metrics.avg_confidence = prediction.confidence
        else:
            # Exponential moving average
            alpha = 0.1
            metrics.avg_confidence = (1 - alpha) * metrics.avg_confidence + alpha * prediction.confidence
        
        # Update response time
        if prediction.processing_time > 0:
            if metrics.response_time == 0.0:
                metrics.response_time = prediction.processing_time
            else:
                alpha = 0.1
                metrics.response_time = (1 - alpha) * metrics.response_time + alpha * prediction.processing_time
        
        # Update accuracy if actual intent is provided
        if actual_intent is not None:
            is_correct = prediction.intent == actual_intent
            self.performance_history[model_name].append({
                'timestamp': datetime.now(),
                'correct': is_correct,
                'confidence': prediction.confidence,
                'processing_time': prediction.processing_time
            })
            
            # Calculate recent accuracy
            recent_predictions = list(self.performance_history[model_name])[-100:]  # Last 100 predictions
            if recent_predictions:
                recent_accuracy = sum(1 for p in recent_predictions if p['correct']) / len(recent_predictions)
                metrics.accuracy = recent_accuracy
        
        # Update success rate (based on whether prediction was made without error)
        success = prediction.intent is not None and prediction.confidence > 0
        if metrics.success_rate == 1.0 and not success:
            metrics.success_rate = 0.9
        elif metrics.success_rate < 1.0:
            alpha = 0.05
            metrics.success_rate = (1 - alpha) * metrics.success_rate + alpha * (1.0 if success else 0.0)
        
        metrics.last_updated = datetime.now()
        
        # Save performance history periodically
        if metrics.prediction_count % 100 == 0:
            self._save_performance_history()
    
    def _calculate_text_complexity(self, text: str) -> float:
        """
        Calculate text complexity score (0-1).
        Based on factors like sentence length, vocabulary diversity, etc.
        """
        if not text:
            return 0.0
        
        words = text.split()
        if not words:
            return 0.0
        
        # Factors contributing to complexity
        avg_word_length = sum(len(word) for word in words) / len(words)
        unique_words_ratio = len(set(words)) / len(words)
        sentence_count = text.count('.') + text.count('!') + text.count('?') + 1
        avg_sentence_length = len(words) / sentence_count
        
        # Normalize and combine factors
        complexity = (
            min(avg_word_length / 10, 1.0) * 0.3 +
            unique_words_ratio * 0.3 +
            min(avg_sentence_length / 20, 1.0) * 0.4
        )
        
        return min(complexity, 1.0)
    
    def _detect_domain_indicators(self, text: str) -> Dict[str, float]:
        """
        Detect domain-specific indicators in the text.
        Returns confidence scores for different domains.
        """
        text_lower = text.lower()
        
        domain_keywords = {
            'technical': ['error', 'bug', 'issue', 'problem', 'not working', 'broken', 'fix'],
            'customer_service': ['help', 'support', 'assistance', 'question', 'information'],
            'appointment': ['appointment', 'schedule', 'book', 'meeting', 'time', 'date'],
            'complaint': ['complaint', 'unhappy', 'dissatisfied', 'problem', 'issue', 'wrong'],
            'greeting': ['hello', 'hi', 'good morning', 'good afternoon', 'hey'],
            'goodbye': ['goodbye', 'bye', 'see you', 'farewell', 'talk later']
        }
        
        domain_scores = {}
        for domain, keywords in domain_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            domain_scores[domain] = min(score / len(keywords), 1.0)
        
        return domain_scores
    
    def _get_domain_model_preference(self, domain: str, model_name: str) -> float:
        """
        Get model preference score for a specific domain.
        Based on known model strengths.
        """
        preferences = {
            'technical': {
                'optimized': 0.3,
                'enhanced': 0.2,
                'llm': 0.4,
                'legacy': 0.1
            },
            'customer_service': {
                'optimized': 0.4,
                'enhanced': 0.3,
                'llm': 0.2,
                'legacy': 0.1
            },
            'appointment': {
                'optimized': 0.5,
                'enhanced': 0.2,
                'llm': 0.2,
                'legacy': 0.1
            },
            'greeting': {
                'optimized': 0.3,
                'enhanced': 0.2,
                'llm': 0.1,
                'legacy': 0.4
            }
        }
        
        return preferences.get(domain, {}).get(model_name, 0.0)
    
    def _load_performance_history(self):
        """Load historical performance data if available"""
        try:
            history_file = os.path.join(
                os.path.dirname(__file__),
                'ensemble_performance_history.pkl'
            )
            if os.path.exists(history_file):
                with open(history_file, 'rb') as f:
                    data = pickle.load(f)
                    self.performance_history = data.get('history', defaultdict(lambda: deque(maxlen=1000)))
                    self.model_metrics = data.get('metrics', defaultdict(PerformanceMetrics))
                logger.info("Loaded ensemble performance history")
        except Exception as e:
            logger.warning(f"Could not load performance history: {e}")
    
    def _save_performance_history(self):
        """Save performance history to disk"""
        try:
            history_file = os.path.join(
                os.path.dirname(__file__),
                'ensemble_performance_history.pkl'
            )
            data = {
                'history': dict(self.performance_history),
                'metrics': dict(self.model_metrics),
                'last_updated': datetime.now()
            }
            with open(history_file, 'wb') as f:
                pickle.dump(data, f)
            logger.debug("Saved ensemble performance history")
        except Exception as e:
            logger.warning(f"Could not save performance history: {e}")
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get a summary of current performance metrics"""
        summary = {
            'strategy': self.strategy.value,
            'models': {},
            'total_predictions': sum(m.prediction_count for m in self.model_metrics.values())
        }
        
        for model_name, metrics in self.model_metrics.items():
            summary['models'][model_name] = {
                'accuracy': round(metrics.accuracy, 3),
                'avg_confidence': round(metrics.avg_confidence, 3),
                'response_time_ms': round(metrics.response_time, 2),
                'success_rate': round(metrics.success_rate, 3),
                'prediction_count': metrics.prediction_count,
                'last_updated': metrics.last_updated.isoformat() if metrics.last_updated else None
            }
        
        return summary

# Global instance for easy access
_ensemble_weighting_instance = None

def get_ensemble_weighting(strategy: WeightingStrategy = WeightingStrategy.ADAPTIVE) -> EnhancedEnsembleWeighting:
    """Get or create the global ensemble weighting instance"""
    global _ensemble_weighting_instance
    if _ensemble_weighting_instance is None:
        _ensemble_weighting_instance = EnhancedEnsembleWeighting(strategy)
    return _ensemble_weighting_instance
