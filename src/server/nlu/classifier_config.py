import os
import logging
from typing import Optional, Tuple, Dict, Any
from enum import Enum

# Import all available classifiers
from .intent_classifier import classify_intent_and_extract_entities as legacy_classify
from .enhanced_intent_classifier import EnhancedIntentClassifier
from .llm_intent_classifier import llm_intent_classifier
from .optimized_intent_classifier import OptimizedIntentClassifier
from .albert_enhanced_classifier import AlbertEnhancedClassifier

logger = logging.getLogger(__name__)

class ClassifierType(Enum):
    """Available intent classifier types"""
    LEGACY = "legacy"  # Original keyword-based classifier
    ENHANCED = "enhanced"  # BART-based transformer classifier
    LLM = "llm"  # LLM-powered classifier
    HYBRID = "hybrid"  # Combination of multiple classifiers
    OPTIMIZED = "optimized"  # 83.8% accuracy optimized Random Forest classifier
    ALBERT = "albert"  # ALBERT-based transformer classifier (65.7% accuracy)

class IntentClassifierManager:
    """
    Manager for different intent classification approaches.
    Allows switching between legacy, enhanced, LLM, and hybrid classifiers.
    """
    
    def __init__(self, classifier_type: ClassifierType = None):
        # Determine classifier type from environment or default
        if classifier_type is None:
            classifier_type_str = os.getenv('INTENT_CLASSIFIER_TYPE', 'llm').lower()
            try:
                self.classifier_type = ClassifierType(classifier_type_str)
            except ValueError:
                logger.warning(f"Invalid classifier type '{classifier_type_str}', defaulting to LLM")
                self.classifier_type = ClassifierType.LLM
        else:
            self.classifier_type = classifier_type
        
        # Initialize classifiers
        self.enhanced_classifier = None
        self.optimized_classifier = None
        self.albert_classifier = None
        self._initialize_classifiers()
        
        logger.info(f"Intent Classifier Manager initialized with type: {self.classifier_type.value}")
    
    def _initialize_classifiers(self):
        """Initialize the required classifiers based on the selected type"""
        try:
            if self.classifier_type in [ClassifierType.ENHANCED, ClassifierType.HYBRID]:
                self.enhanced_classifier = EnhancedIntentClassifier()
                logger.info("Enhanced classifier initialized")
        except Exception as e:
            logger.error(f"Failed to initialize enhanced classifier: {e}")
            if self.classifier_type == ClassifierType.ENHANCED:
                logger.warning("Falling back to LLM classifier")
                self.classifier_type = ClassifierType.LLM
        
        try:
            if self.classifier_type in [ClassifierType.OPTIMIZED, ClassifierType.HYBRID]:
                self.optimized_classifier = OptimizedIntentClassifier()
                logger.info("Optimized classifier initialized")
        except Exception as e:
            logger.error(f"Failed to initialize optimized classifier: {e}")
            if self.classifier_type == ClassifierType.OPTIMIZED:
                logger.warning("Falling back to LLM classifier")
                self.classifier_type = ClassifierType.LLM
        
        try:
            if self.classifier_type in [ClassifierType.ALBERT, ClassifierType.HYBRID]:
                self.albert_classifier = AlbertEnhancedClassifier()
                logger.info("ALBERT classifier initialized")
        except Exception as e:
            logger.error(f"Failed to initialize ALBERT classifier: {e}")
            if self.classifier_type == ClassifierType.ALBERT:
                logger.warning("Falling back to LLM classifier")
                self.classifier_type = ClassifierType.LLM
    
    async def classify_intent_and_extract_entities(
        self, 
        text: str, 
        previous_intent: Optional[str] = None
    ) -> Tuple[str, Dict[str, Any], float]:
        """
        Classify intent using the configured classifier type.
        
        Args:
            text (str): The user's input text
            previous_intent (Optional[str]): Previous intent for context
        
        Returns:
            Tuple[str, Dict[str, Any], float]: (intent, entities, confidence)
        """
        if not text or not text.strip():
            return "unclear_request", {}, 0.1
        
        try:
            if self.classifier_type == ClassifierType.LEGACY:
                return await self._classify_legacy(text, previous_intent)
            elif self.classifier_type == ClassifierType.ENHANCED:
                return await self._classify_enhanced(text, previous_intent)
            elif self.classifier_type == ClassifierType.LLM:
                return await self._classify_llm(text, previous_intent)
            elif self.classifier_type == ClassifierType.OPTIMIZED:
                return await self._classify_optimized(text, previous_intent)
            elif self.classifier_type == ClassifierType.ALBERT:
                return await self._classify_albert(text, previous_intent)
            elif self.classifier_type == ClassifierType.HYBRID:
                return await self._classify_hybrid(text, previous_intent)
            else:
                logger.error(f"Unknown classifier type: {self.classifier_type}")
                return await self._classify_llm(text, previous_intent)  # Fallback to LLM
        
        except Exception as e:
            logger.error(f"Error in intent classification: {e}")
            # Fallback to legacy classifier
            return await self._classify_legacy(text, previous_intent)
    
    async def _classify_legacy(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """Use the legacy keyword-based classifier"""
        try:
            # The legacy classifier is synchronous
            intent, entities = legacy_classify(text, previous_intent)
            # Legacy classifier doesn't return confidence, so we estimate it
            confidence = 0.8 if intent != "other_request" else 0.3
            return intent, entities, confidence
        except Exception as e:
            logger.error(f"Legacy classifier error: {e}")
            return "other_request", {}, 0.2
    
    async def _classify_enhanced(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """Use the enhanced BART-based classifier"""
        try:
            if self.enhanced_classifier is None:
                logger.warning("Enhanced classifier not available, falling back to LLM")
                return await self._classify_llm(text, previous_intent)
            
            # Enhanced classifier returns (intent, entities, confidence)
            return self.enhanced_classifier.classify_intent_and_extract_entities(text, previous_intent)
        except Exception as e:
            logger.error(f"Enhanced classifier error: {e}")
            return await self._classify_llm(text, previous_intent)
    
    async def _classify_llm(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """Use the LLM-powered classifier"""
        try:
            return await llm_intent_classifier.classify_intent_and_extract_entities(text, previous_intent)
        except Exception as e:
            logger.error(f"LLM classifier error: {e}")
            return "other_request", {}, 0.2
    
    async def _classify_optimized(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """Use the optimized 83.8% accuracy classifier"""
        try:
            if self.optimized_classifier is None:
                logger.warning("Optimized classifier not available, falling back to LLM")
                return await self._classify_llm(text, previous_intent)
            
            # Optimized classifier returns (intent, entities, confidence)
            return self.optimized_classifier.classify_intent_and_extract_entities(text, previous_intent)
        except Exception as e:
            logger.error(f"Optimized classifier error: {e}")
            return await self._classify_llm(text, previous_intent)
    
    async def _classify_albert(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """Use the ALBERT-enhanced classifier (65.7% accuracy)"""
        try:
            if self.albert_classifier is None:
                logger.warning("ALBERT classifier not available, falling back to LLM")
                return await self._classify_llm(text, previous_intent)
            
            # ALBERT classifier is synchronous, returns (intent, entities, confidence)
            intent, entities, confidence = self.albert_classifier.classify_intent_and_extract_entities(text, previous_intent)
            logger.info(f"ALBERT classification: {intent} (confidence: {confidence:.2f})")
            return intent, entities, confidence
        except Exception as e:
            logger.error(f"ALBERT classifier error: {e}")
            return await self._classify_llm(text, previous_intent)
    
    async def _classify_hybrid(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """
        Use a hybrid approach combining multiple classifiers.
        Uses LLM as primary with enhanced as fallback.
        """
        try:
            # Try LLM first
            llm_intent, llm_entities, llm_confidence = await self._classify_llm(text, previous_intent)
            
            # If LLM confidence is high enough, use it
            if llm_confidence >= 0.7:
                return llm_intent, llm_entities, llm_confidence
            
            # Otherwise, try enhanced classifier for comparison
            if self.enhanced_classifier is not None:
                enhanced_intent, enhanced_entities, enhanced_confidence = await self._classify_enhanced(text, previous_intent)
                
                # If enhanced classifier is more confident, use it
                if enhanced_confidence > llm_confidence:
                    logger.info(f"Hybrid: Using enhanced classifier result (confidence: {enhanced_confidence:.2f} vs {llm_confidence:.2f})")
                    return enhanced_intent, enhanced_entities, enhanced_confidence
            
            # Default to LLM result
            return llm_intent, llm_entities, llm_confidence
            
        except Exception as e:
            logger.error(f"Hybrid classifier error: {e}")
            return await self._classify_legacy(text, previous_intent)
    
    def get_classifier_info(self) -> Dict[str, Any]:
        """Get information about the current classifier configuration"""
        info = {
            "type": self.classifier_type.value,
            "enhanced_available": self.enhanced_classifier is not None,
            "optimized_available": self.optimized_classifier is not None,
            "albert_available": self.albert_classifier is not None,
            "llm_available": True,  # LLM is always available through the manager
        }
        
        # Add optimized model info if available
        if self.optimized_classifier is not None:
            info["optimized_model_info"] = self.optimized_classifier.get_model_info()
        
        # Add cache stats if using LLM
        if self.classifier_type in [ClassifierType.LLM, ClassifierType.HYBRID]:
            info["llm_cache_stats"] = llm_intent_classifier.get_cache_stats()
        
        return info
    
    def switch_classifier(self, new_type: ClassifierType):
        """Switch to a different classifier type"""
        old_type = self.classifier_type
        self.classifier_type = new_type
        self._initialize_classifiers()
        logger.info(f"Switched classifier from {old_type.value} to {new_type.value}")
    
    def clear_caches(self):
        """Clear all classifier caches"""
        llm_intent_classifier.clear_cache()
        logger.info("All classifier caches cleared")

# Global instance for easy import
classifier_manager = IntentClassifierManager()

# Convenience function for backward compatibility
async def classify_intent_and_extract_entities(
    text: str, 
    previous_intent: Optional[str] = None
) -> Tuple[str, Dict[str, Any], float]:
    """
    Main entry point for intent classification.
    Uses the configured classifier manager.
    """
    return await classifier_manager.classify_intent_and_extract_entities(text, previous_intent)

# Synchronous wrapper for compatibility
def classify_intent_sync(
    text: str, 
    previous_intent: Optional[str] = None
) -> Tuple[str, Dict[str, Any], float]:
    """
    Synchronous wrapper for intent classification.
    """
    import asyncio
    
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # If we're in an async context, we can't use run()
            logger.warning("Cannot run async classification in existing event loop")
            # Fallback to legacy classifier
            intent, entities = legacy_classify(text, previous_intent)
            confidence = 0.8 if intent != "other_request" else 0.3
            return intent, entities, confidence
        else:
            return loop.run_until_complete(
                classify_intent_and_extract_entities(text, previous_intent)
            )
    except RuntimeError:
        return asyncio.run(
            classify_intent_and_extract_entities(text, previous_intent)
        )