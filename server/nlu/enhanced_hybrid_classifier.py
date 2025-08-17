import os
import logging
import asyncio
import time
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

# Configure logger first
logger = logging.getLogger(__name__)

# Import existing classifiers
from .intent_classifier import classify_intent_and_extract_entities as legacy_classify
from .enhanced_intent_classifier import EnhancedIntentClassifier
from .optimized_intent_classifier import OptimizedIntentClassifier

# Import LLM classifier with error handling
try:
    from .llm_intent_classifier import llm_intent_classifier
    LLM_AVAILABLE = True
except ImportError as e:
    logger.warning(f"LLM classifier not available: {e}")
    LLM_AVAILABLE = False
    llm_intent_classifier = None

# Import the new ensemble weighting system
from .enhanced_ensemble_weighting import (
    EnhancedEnsembleWeighting, 
    WeightingStrategy, 
    ModelPrediction,
    get_ensemble_weighting
)

class EnhancedHybridClassifier:
    """
    Enhanced Hybrid Intent Classifier with Advanced Ensemble Weighting
    
    This classifier implements Strategy 2: Improved Ensemble Weighting
    
    Key Features:
    1. Dynamic ensemble weighting based on confidence and performance
    2. Real-time performance tracking and adaptation
    3. Uncertainty-aware decision making
    4. Context-sensitive model selection
    5. Fallback mechanisms for robustness
    
    Research Contributions:
    - Advanced multi-strategy ensemble weighting
    - Production-ready performance monitoring
    - Adaptive model selection based on input characteristics
    - Uncertainty quantification for ensemble decisions
    """
    
    def __init__(self, 
                 weighting_strategy: WeightingStrategy = WeightingStrategy.ADAPTIVE,
                 enable_performance_tracking: bool = True):
        
        self.weighting_strategy = weighting_strategy
        self.enable_performance_tracking = enable_performance_tracking
        
        # Initialize ensemble weighting system
        self.ensemble_weighting = get_ensemble_weighting(weighting_strategy)
        
        # Initialize classifiers
        self.classifiers = {}
        self._initialize_classifiers()
        
        # Performance tracking
        self.prediction_count = 0
        self.total_processing_time = 0.0
        self.error_count = 0
        
        logger.info(f"Enhanced Hybrid Classifier initialized with {weighting_strategy.value} weighting")
    
    def _initialize_classifiers(self):
        """Initialize all available classifiers with error handling"""
        
        # Initialize Optimized Classifier (highest priority)
        try:
            self.classifiers['optimized'] = OptimizedIntentClassifier()
            logger.info("✅ Optimized classifier initialized (83.8% accuracy)")
        except Exception as e:
            logger.warning(f"⚠️ Failed to initialize optimized classifier: {e}")
        
        # Initialize Enhanced Classifier
        try:
            self.classifiers['enhanced'] = EnhancedIntentClassifier()
            logger.info("✅ Enhanced classifier initialized (BART-based)")
        except Exception as e:
            logger.warning(f"⚠️ Failed to initialize enhanced classifier: {e}")
        
        # LLM classifier availability check
        if LLM_AVAILABLE:
            self.classifiers['llm'] = 'llm_available'
            logger.info("✅ LLM classifier available")
        else:
            logger.warning("⚠️ LLM classifier not available - will use fallback methods")
        
        # Legacy classifier as fallback
        self.classifiers['legacy'] = 'legacy_available'
        logger.info("✅ Legacy classifier available (fallback)")
        
        logger.info(f"Initialized {len([k for k, v in self.classifiers.items() if v != 'failed'])} classifiers")
    
    async def classify_intent_and_extract_entities(
        self, 
        text: str, 
        previous_intent: Optional[str] = None,
        context: Dict[str, Any] = None
    ) -> Tuple[str, Dict[str, Any], float]:
        """
        Main classification method using enhanced ensemble weighting.
        
        Args:
            text: Input text to classify
            previous_intent: Previous intent for context
            context: Additional context information
            
        Returns:
            Tuple of (intent, entities, confidence)
        """
        start_time = time.time()
        
        if not text or not text.strip():
            return "unclear_request", {}, 0.1
        
        try:
            # Get predictions from all available models
            predictions = await self._get_all_predictions(text, previous_intent, context)
            
            if not predictions:
                logger.warning("No predictions available, using fallback")
                return await self._fallback_classification(text, previous_intent)
            
            # Calculate ensemble weights using the enhanced weighting system
            weights = self.ensemble_weighting.calculate_ensemble_weights(
                predictions, text, context
            )
            
            # Create weighted ensemble prediction
            final_result = self._create_weighted_ensemble(
                predictions, weights, text, context
            )
            
            # Update performance tracking
            processing_time = (time.time() - start_time) * 1000
            self._update_performance_metrics(predictions, processing_time)
            
            # Add metadata
            final_result['metadata'] = {
                'processing_time_ms': round(processing_time, 2),
                'weighting_strategy': self.weighting_strategy.value,
                'model_weights': weights,
                'prediction_count': len(predictions),
                'method': 'enhanced_hybrid_ensemble'
            }
            
            return final_result['intent'], final_result['entities'], final_result['confidence']
            
        except Exception as e:
            logger.error(f"Error in enhanced hybrid classification: {e}")
            self.error_count += 1
            return await self._fallback_classification(text, previous_intent)
    
    async def _get_all_predictions(self, 
                                 text: str, 
                                 previous_intent: Optional[str] = None,
                                 context: Dict[str, Any] = None) -> List[ModelPrediction]:
        """
        Get predictions from all available models.
        """
        predictions = []
        
        # Get optimized classifier prediction
        if 'optimized' in self.classifiers and self.classifiers['optimized'] != 'failed':
            try:
                start_time = time.time()
                result = self.classifiers['optimized'].classify(text)
                processing_time = (time.time() - start_time) * 1000
                
                prediction = ModelPrediction(
                    intent=result['intent'],
                    confidence=result['confidence'],
                    model_name='optimized',
                    processing_time=processing_time,
                    entities={},
                    metadata={'method': 'random_forest', 'accuracy': '83.8%'}
                )
                predictions.append(prediction)
                
            except Exception as e:
                logger.warning(f"Optimized classifier error: {e}")
        
        # Get enhanced classifier prediction
        if 'enhanced' in self.classifiers and self.classifiers['enhanced'] != 'failed':
            try:
                start_time = time.time()
                intent, entities, confidence = self.classifiers['enhanced'].classify_intent_and_extract_entities(
                    text, previous_intent, context
                )
                processing_time = (time.time() - start_time) * 1000
                
                prediction = ModelPrediction(
                    intent=intent,
                    confidence=confidence,
                    model_name='enhanced',
                    processing_time=processing_time,
                    entities=entities,
                    metadata={'method': 'bart_transformer'}
                )
                predictions.append(prediction)
                
            except Exception as e:
                logger.warning(f"Enhanced classifier error: {e}")
        
        # Get LLM prediction (with rate limiting) - only if available
        if LLM_AVAILABLE and llm_intent_classifier:
            try:
                start_time = time.time()
                intent, entities, confidence = await llm_intent_classifier.classify_intent_and_extract_entities(
                    text, previous_intent
                )
                processing_time = (time.time() - start_time) * 1000
                
                prediction = ModelPrediction(
                    intent=intent,
                    confidence=confidence,
                    model_name='llm',
                    processing_time=processing_time,
                    entities=entities,
                    metadata={'method': 'llm_powered'}
                )
                predictions.append(prediction)
                
            except Exception as e:
                logger.warning(f"LLM classifier error: {e}")
        else:
            logger.debug("LLM classifier not available, skipping LLM prediction")
        
        # Get legacy prediction as fallback
        if len(predictions) < 2:  # Only if we need more predictions
            try:
                start_time = time.time()
                intent, entities = legacy_classify(text, previous_intent)
                processing_time = (time.time() - start_time) * 1000
                
                # Estimate confidence for legacy classifier
                confidence = 0.8 if intent != "other_request" else 0.3
                
                prediction = ModelPrediction(
                    intent=intent,
                    confidence=confidence,
                    model_name='legacy',
                    processing_time=processing_time,
                    entities=entities,
                    metadata={'method': 'keyword_based'}
                )
                predictions.append(prediction)
                
            except Exception as e:
                logger.warning(f"Legacy classifier error: {e}")
        
        return predictions
    
    def _create_weighted_ensemble(self, 
                                predictions: List[ModelPrediction], 
                                weights: Dict[str, float],
                                text: str,
                                context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create the final ensemble prediction using calculated weights.
        """
        if not predictions:
            return {
                'intent': 'unknown',
                'confidence': 0.0,
                'entities': {},
                'uncertainty': 1.0
            }
        
        # Calculate weighted intent scores
        intent_scores = {}
        total_weight = 0.0
        confidence_values = []
        all_entities = {}
        
        for prediction in predictions:
            model_name = prediction.model_name
            weight = weights.get(model_name, 0.0)
            
            if weight > 0:
                intent = prediction.intent
                confidence = prediction.confidence
                
                # Accumulate weighted scores
                if intent in intent_scores:
                    intent_scores[intent] += confidence * weight
                else:
                    intent_scores[intent] = confidence * weight
                
                total_weight += weight
                confidence_values.append(confidence)
                
                # Merge entities
                if prediction.entities:
                    all_entities.update(prediction.entities)
        
        # Normalize scores
        if total_weight > 0:
            intent_scores = {k: v / total_weight for k, v in intent_scores.items()}
        
        # Get best intent
        if intent_scores:
            best_intent = max(intent_scores.items(), key=lambda x: x[1])
            final_intent = best_intent[0]
            base_confidence = best_intent[1]
        else:
            final_intent = predictions[0].intent
            base_confidence = predictions[0].confidence
        
        # Calculate uncertainty
        uncertainty = 0.0
        if len(confidence_values) > 1:
            import numpy as np
            uncertainty = float(np.std(confidence_values))
        
        # Apply consensus bonus
        consensus_count = sum(1 for pred in predictions if pred.intent == final_intent)
        consensus_bonus = 0.0
        if consensus_count > 1:
            consensus_bonus = min(0.2, 0.1 * (consensus_count - 1))
        
        # Calculate final confidence with uncertainty consideration
        final_confidence = min(1.0, base_confidence + consensus_bonus - uncertainty * 0.5)
        
        # Determine confidence level
        if final_confidence >= 0.8:
            confidence_level = 'very_high'
        elif final_confidence >= 0.6:
            confidence_level = 'high'
        elif final_confidence >= 0.4:
            confidence_level = 'medium'
        elif final_confidence >= 0.2:
            confidence_level = 'low'
        else:
            confidence_level = 'very_low'
        
        return {
            'intent': final_intent,
            'confidence': final_confidence,
            'entities': all_entities,
            'uncertainty': uncertainty,
            'confidence_level': confidence_level,
            'consensus_count': consensus_count,
            'intent_scores': intent_scores,
            'base_predictions': [
                {
                    'model': pred.model_name,
                    'intent': pred.intent,
                    'confidence': pred.confidence,
                    'weight': weights.get(pred.model_name, 0.0)
                }
                for pred in predictions
            ]
        }
    
    def _update_performance_metrics(self, predictions: List[ModelPrediction], processing_time: float):
        """
        Update performance metrics for the ensemble and individual models.
        """
        self.prediction_count += 1
        self.total_processing_time += processing_time
        
        # Update individual model metrics
        if self.enable_performance_tracking:
            for prediction in predictions:
                self.ensemble_weighting.update_performance_metrics(
                    prediction.model_name, prediction
                )
    
    async def _fallback_classification(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """
        Fallback classification when ensemble fails.
        """
        try:
            # Try legacy classifier first
            intent, entities = legacy_classify(text, previous_intent)
            confidence = 0.6 if intent != "other_request" else 0.2
            return intent, entities, confidence
        except Exception as e:
            logger.error(f"Fallback classification failed: {e}")
            return "other_request", {}, 0.1
    
    def update_model_feedback(self, 
                            text: str, 
                            predicted_intent: str, 
                            actual_intent: str,
                            feedback_score: float = None):
        """
        Update model performance based on feedback.
        
        Args:
            text: The input text that was classified
            predicted_intent: The intent that was predicted
            actual_intent: The actual correct intent
            feedback_score: Optional user feedback score (0-1)
        """
        if not self.enable_performance_tracking:
            return
        
        # This would typically be called after getting user feedback
        # For now, we'll track accuracy based on intent matching
        is_correct = predicted_intent == actual_intent
        
        # Update metrics for all models that participated in the last prediction
        # This is a simplified version - in practice, you'd track which models
        # contributed to each prediction
        for model_name in self.classifiers.keys():
            if model_name in ['optimized', 'enhanced', 'llm', 'legacy']:
                # Create a dummy prediction for feedback
                dummy_prediction = ModelPrediction(
                    intent=predicted_intent,
                    confidence=0.5,  # We don't have the original confidence
                    model_name=model_name
                )
                self.ensemble_weighting.update_performance_metrics(
                    model_name, dummy_prediction, actual_intent, feedback_score
                )
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive performance summary.
        """
        ensemble_summary = self.ensemble_weighting.get_performance_summary()
        
        avg_processing_time = (
            self.total_processing_time / self.prediction_count 
            if self.prediction_count > 0 else 0.0
        )
        
        error_rate = self.error_count / self.prediction_count if self.prediction_count > 0 else 0.0
        
        return {
            'ensemble_metrics': ensemble_summary,
            'hybrid_classifier_metrics': {
                'total_predictions': self.prediction_count,
                'avg_processing_time_ms': round(avg_processing_time, 2),
                'error_rate': round(error_rate, 3),
                'weighting_strategy': self.weighting_strategy.value,
                'available_models': list(self.classifiers.keys())
            }
        }
    
    def set_weighting_strategy(self, strategy: WeightingStrategy):
        """
        Change the ensemble weighting strategy.
        """
        self.weighting_strategy = strategy
        self.ensemble_weighting.strategy = strategy
        logger.info(f"Weighting strategy changed to: {strategy.value}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about available models and their status.
        """
        model_info = {}
        
        for model_name, classifier in self.classifiers.items():
            if model_name == 'optimized' and hasattr(classifier, 'get_model_info'):
                model_info[model_name] = classifier.get_model_info()
            elif model_name == 'enhanced':
                model_info[model_name] = {
                    'type': 'BART-based transformer',
                    'status': 'available' if classifier != 'failed' else 'failed'
                }
            elif model_name == 'llm':
                model_info[model_name] = {
                    'type': 'LLM-powered',
                    'status': 'available'
                }
            elif model_name == 'legacy':
                model_info[model_name] = {
                    'type': 'Keyword-based',
                    'status': 'available'
                }
        
        return {
            'models': model_info,
            'weighting_strategy': self.weighting_strategy.value,
            'performance_tracking': self.enable_performance_tracking
        }

# Global instance for easy access
_enhanced_hybrid_instance = None

def get_enhanced_hybrid_classifier(
    weighting_strategy: WeightingStrategy = WeightingStrategy.ADAPTIVE
) -> EnhancedHybridClassifier:
    """Get or create the global enhanced hybrid classifier instance"""
    global _enhanced_hybrid_instance
    if _enhanced_hybrid_instance is None:
        _enhanced_hybrid_instance = EnhancedHybridClassifier(weighting_strategy)
    return _enhanced_hybrid_instance

# Convenience function for backward compatibility
async def classify_intent_and_extract_entities(
    text: str, 
    previous_intent: Optional[str] = None,
    context: Dict[str, Any] = None
) -> Tuple[str, Dict[str, Any], float]:
    """Main entry point for enhanced hybrid classification"""
    classifier = get_enhanced_hybrid_classifier()
    return await classifier.classify_intent_and_extract_entities(text, previous_intent, context)