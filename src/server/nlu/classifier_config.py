import asyncio
import logging
from functools import lru_cache
from typing import Optional, Tuple, Dict, Any
from enum import Enum

from server.config import get_settings

# Import all available classifiers
from .intent_classifier import classify_intent_and_extract_entities as legacy_classify
from .llm_intent_classifier import llm_intent_classifier
from .albert_enhanced_classifier import AlbertEnhancedClassifier
from .intent_mapper import IntentMapper

logger = logging.getLogger(__name__)

# EnhancedIntentClassifier (BART zero-shot) needs spacy + datasets on top of
# transformers/torch, which aren't part of the core install. It's only needed
# for ClassifierType.ENHANCED, not the default hybrid/albert/llm paths, so a
# missing install shouldn't stop the server from starting.
try:
    from .enhanced_intent_classifier import EnhancedIntentClassifier
    ENHANCED_CLASSIFIER_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Enhanced (BART) classifier unavailable, missing dependency: {e}")
    EnhancedIntentClassifier = None
    ENHANCED_CLASSIFIER_AVAILABLE = False

class ClassifierType(Enum):
    """Available intent classifier types"""
    LEGACY = "legacy"  # Original keyword-based classifier
    ENHANCED = "enhanced"  # BART-based transformer classifier
    LLM = "llm"  # LLM-powered classifier
    HYBRID = "hybrid"  # Rule-based -> finetuned/ALBERT -> LLM cascade (see _classify_hybrid)
    ALBERT = "albert"  # Rule-based fast path + ALBERT transformer fallback
    FINETUNED = "finetuned"  # In-domain embedding + trained head (see embedding_classifier.py)

class IntentClassifierManager:
    """
    Manager for different intent classification approaches.
    Allows switching between legacy, enhanced, LLM, and hybrid classifiers.
    """
    
    def __init__(self, classifier_type: ClassifierType = None):
        # Determine classifier type from settings or default
        if classifier_type is None:
            classifier_type_str = get_settings().intent_classifier_type.lower()
            try:
                self.classifier_type = ClassifierType(classifier_type_str)
            except ValueError:
                logger.warning(f"Invalid classifier type '{classifier_type_str}', defaulting to LLM")
                self.classifier_type = ClassifierType.LLM
        else:
            self.classifier_type = classifier_type
        
        # Initialize classifiers
        self.enhanced_classifier = None
        self.albert_classifier = None
        self.finetuned_classifier = None
        self.intent_mapper = IntentMapper()
        # Confidence at/above which the hybrid cascade trusts the rule/ALBERT
        # tier and skips the LLM adjudication call entirely.
        self.hybrid_confidence_threshold = get_settings().hybrid_confidence_threshold
        self._initialize_classifiers()
        
        logger.info(f"Intent Classifier Manager initialized with type: {self.classifier_type.value}")
    
    def _initialize_classifiers(self):
        """Initialize the required classifiers based on the selected type"""
        try:
            if self.classifier_type == ClassifierType.ENHANCED:
                self.enhanced_classifier = EnhancedIntentClassifier()
                logger.info("Enhanced classifier initialized")
        except Exception as e:
            logger.error(f"Failed to initialize enhanced classifier: {e}")
            if self.classifier_type == ClassifierType.ENHANCED:
                logger.warning("Falling back to LLM classifier")
                self.classifier_type = ClassifierType.LLM

        # In-domain fine-tuned tier (preferred tier-2 for HYBRID when trained).
        try:
            if self.classifier_type in [ClassifierType.FINETUNED, ClassifierType.HYBRID]:
                from .embedding_classifier import EmbeddingIntentClassifier
                self.finetuned_classifier = EmbeddingIntentClassifier()
                logger.info("Fine-tuned embedding classifier initialized")
        except Exception as e:
            logger.warning(f"Fine-tuned classifier unavailable ({e})")
            if self.classifier_type == ClassifierType.FINETUNED:
                logger.warning("Falling back to LLM classifier")
                self.classifier_type = ClassifierType.LLM

        # ALBERT is the HYBRID tier-2 fallback when the fine-tuned model isn't present.
        try:
            need_albert = self.classifier_type == ClassifierType.ALBERT or (
                self.classifier_type == ClassifierType.HYBRID and self.finetuned_classifier is None
            )
            if need_albert:
                self.albert_classifier = AlbertEnhancedClassifier()
                logger.info("ALBERT classifier initialized (rule-based fast path + ALBERT fallback)")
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
            elif self.classifier_type == ClassifierType.ALBERT:
                return await self._classify_albert(text, previous_intent)
            elif self.classifier_type == ClassifierType.FINETUNED:
                return await self._classify_finetuned(text, previous_intent)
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
            # The legacy classifier is synchronous and returns
            # (intent, entities, confidence).
            intent, entities, _conf = legacy_classify(text, previous_intent)
            # Normalize confidence to the manager's scale.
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
    
    async def _classify_albert(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """Use the ALBERT-enhanced classifier (65.7% accuracy)"""
        try:
            if self.albert_classifier is None:
                logger.warning("ALBERT classifier not available, falling back to LLM")
                return await self._classify_llm(text, previous_intent)
            
            # ALBERT inference is synchronous and CPU/GPU-bound; run it off the
            # event loop so it doesn't block other requests.
            intent, entities, confidence = await asyncio.to_thread(
                self.albert_classifier.classify_intent_and_extract_entities, text, previous_intent
            )
            logger.info(f"ALBERT classification: {intent} (confidence: {confidence:.2f})")
            return intent, entities, confidence
        except Exception as e:
            logger.error(f"ALBERT classifier error: {e}")
            return await self._classify_llm(text, previous_intent)

    async def _classify_finetuned(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """Use the in-domain fine-tuned embedding classifier."""
        try:
            if self.finetuned_classifier is None:
                logger.warning("Fine-tuned classifier not available, falling back to LLM")
                return await self._classify_llm(text, previous_intent)
            # Embedding inference is synchronous; run it off the event loop.
            intent, entities, confidence = await asyncio.to_thread(
                self.finetuned_classifier.classify_intent_and_extract_entities, text, previous_intent
            )
            return intent, entities, confidence
        except Exception as e:
            logger.error(f"Fine-tuned classifier error: {e}")
            return await self._classify_llm(text, previous_intent)

    async def _classify_tier2(self, text: str, previous_intent: Optional[str] = None):
        """Tier-2 of the hybrid cascade: the in-domain fine-tuned model when
        trained, else the ALBERT model, else nothing (None confidence 0)."""
        if self.finetuned_classifier is not None:
            intent, entities, conf = await asyncio.to_thread(
                self.finetuned_classifier.classify_intent_and_extract_entities, text, previous_intent
            )
            return intent, entities, conf, "finetuned"
        if self.albert_classifier is not None:
            intent, entities, conf = await asyncio.to_thread(
                self.albert_classifier.classify_intent_and_extract_entities, text, previous_intent
            )
            return intent, entities, conf, "albert"
        return None, {}, 0.0, "none"

    async def _classify_hybrid(self, text: str, previous_intent: Optional[str] = None) -> Tuple[str, Dict[str, Any], float]:
        """
        Genuine cascade: rule-based -> in-domain model (fine-tuned, or ALBERT as
        fallback) -> LLM. Tier-2 runs its own rule-based fast path first, so the
        LLM is only called — and only costs a request — when tier-2 wasn't
        confident enough.
        """
        try:
            t2_intent, t2_entities, t2_confidence, t2_name = await self._classify_tier2(text, previous_intent)

            if t2_confidence >= self.hybrid_confidence_threshold:
                logger.info(f"Hybrid: {t2_name} tier confident enough ({t2_confidence:.2f}), skipping LLM")
                return t2_intent, t2_entities, t2_confidence

            # Tier-2 wasn't confident -- ask the LLM to adjudicate.
            llm_intent, llm_entities, llm_confidence = await self._classify_llm(text, previous_intent)

            if t2_intent is not None and self.intent_mapper.are_equivalent(t2_intent, llm_intent):
                # Tiers agree -- return the LLM's phrasing with a confidence boost.
                confidence = max(llm_confidence, t2_confidence)
                return llm_intent, llm_entities or t2_entities, confidence

            if llm_confidence >= t2_confidence:
                return llm_intent, llm_entities, llm_confidence

            return t2_intent, t2_entities, t2_confidence

        except Exception as e:
            logger.error(f"Hybrid classifier error: {e}")
            return await self._classify_legacy(text, previous_intent)
    
    def get_classifier_info(self) -> Dict[str, Any]:
        """Get information about the current classifier configuration"""
        info = {
            "type": self.classifier_type.value,
            "enhanced_available": self.enhanced_classifier is not None,
            "albert_available": self.albert_classifier is not None,
            "finetuned_available": self.finetuned_classifier is not None,
            "llm_available": True,  # LLM is always available through the manager
        }
        if self.finetuned_classifier is not None:
            info["finetuned_model_info"] = self.finetuned_classifier.meta

        # Add ALBERT's internal rule-based/ALBERT usage split if available
        if self.albert_classifier is not None:
            info["albert_classifier_stats"] = self.albert_classifier.get_performance_stats()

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

@lru_cache
def get_classifier_manager() -> IntentClassifierManager:
    """Lazily build the shared classifier manager on first use.

    Constructing the manager loads the ALBERT model, so this is deliberately
    NOT done at import time — importing this module has no side effects, which
    keeps the app importable (and testable) without downloading models. The
    FastAPI lifespan calls this once at startup to warm it up.
    """
    return IntentClassifierManager()

# Convenience function for backward compatibility
async def classify_intent_and_extract_entities(
    text: str,
    previous_intent: Optional[str] = None
) -> Tuple[str, Dict[str, Any], float]:
    """
    Main entry point for intent classification.
    Uses the configured classifier manager.
    """
    return await get_classifier_manager().classify_intent_and_extract_entities(text, previous_intent)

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