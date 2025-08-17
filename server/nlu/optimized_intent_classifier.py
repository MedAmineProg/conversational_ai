import os
import pickle
import logging
from typing import Tuple, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)

class OptimizedIntentClassifier:
    """
    Optimized Intent Classifier using the 83.8% accuracy model.
    This classifier uses the trained Random Forest model with optimized features.
    """
    
    def __init__(self, model_path: str = None):
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.is_loaded = False
        
        # Default model path
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                'evaluation_results',
                'final_aligned_model_20250815_162547.pkl'
            )
        
        self.model_path = model_path
        self._load_model()
    
    def _load_model(self):
        """Load the trained model and components"""
        try:
            if not os.path.exists(self.model_path):
                logger.error(f"Model file not found: {self.model_path}")
                return
            
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            # Extract model components
            self.model = model_data.get('classifier')
            self.vectorizer = model_data.get('tfidf_vectorizer')
            self.accuracy = model_data.get('accuracy', 0.0)
            
            if self.model and self.vectorizer:
                self.is_loaded = True
                logger.info(f"Optimized model loaded successfully from {self.model_path}")
                logger.info(f"Model supports {len(self.model.classes_)} intent classes")
                logger.info(f"Model accuracy: {self.accuracy:.1%}")
            else:
                logger.error("Model file is missing required components")
                
        except Exception as e:
            logger.error(f"Failed to load optimized model: {e}")
            self.is_loaded = False
    
    def _extract_pattern_features(self, text: str) -> list:
        """Extract the same pattern features used during training"""
        import re
        
        features = []
        text_lower = text.lower()
        
        # Length features
        features.append(len(text.split()))  # Word count
        features.append(len(text))  # Character count
        
        # Question patterns
        features.append(1 if '?' in text else 0)
        features.append(1 if text_lower.startswith(('what', 'how', 'when', 'where', 'why', 'who')) else 0)
        
        # Urgency patterns
        urgency_words = ['urgent', 'emergency', 'asap', 'immediately', 'help', 'problem']
        features.append(sum(1 for word in urgency_words if word in text_lower))
        
        # Politeness patterns
        polite_words = ['please', 'thank', 'sorry', 'excuse', 'appreciate']
        features.append(sum(1 for word in polite_words if word in text_lower))
        
        # Appointment patterns
        appointment_words = ['appointment', 'schedule', 'book', 'meeting', 'time', 'date']
        features.append(sum(1 for word in appointment_words if word in text_lower))
        
        # Agent request patterns
        agent_words = ['agent', 'representative', 'person', 'human', 'speak', 'talk']
        features.append(sum(1 for word in agent_words if word in text_lower))
        
        # Technical patterns
        tech_words = ['technical', 'support', 'issue', 'problem', 'error', 'bug', 'fix']
        features.append(sum(1 for word in tech_words if word in text_lower))
        
        # Transfer patterns
        transfer_words = ['transfer', 'department', 'forward', 'redirect', 'connect']
        features.append(sum(1 for word in transfer_words if word in text_lower))
        
        # Message patterns
        message_words = ['message', 'leave', 'voicemail', 'callback', 'call back']
        features.append(sum(1 for word in message_words if word in text_lower))
        
        # Complaint patterns
        complaint_words = ['complaint', 'complain', 'unhappy', 'dissatisfied', 'angry', 'frustrated']
        features.append(sum(1 for word in complaint_words if word in text_lower))
        
        return features
    
    def classify_intent_and_extract_entities(
        self, 
        text: str, 
        previous_intent: Optional[str] = None
    ) -> Tuple[str, Dict[str, Any], float]:
        """
        Classify intent and extract entities from text.
        
        Args:
            text (str): Input text to classify
            previous_intent (Optional[str]): Previous intent for context
        
        Returns:
            Tuple[str, Dict[str, Any], float]: (intent, entities, confidence)
        """
        if not self.is_loaded:
            logger.warning("Optimized model not loaded, returning default")
            return "other_request", {}, 0.1
        
        if not text or not text.strip():
            return "unclear_request", {}, 0.1
        
        try:
            # Vectorize the text using the saved TfidfVectorizer
            text_vector = self.vectorizer.transform([text])
            
            # Extract pattern features
            pattern_features = self._extract_pattern_features(text)
            
            # Combine TF-IDF and pattern features
            from scipy.sparse import hstack, csr_matrix
            combined_features = hstack([text_vector, csr_matrix([pattern_features])])
            
            # Get prediction probabilities
            probabilities = self.model.predict_proba(combined_features)[0]
            
            # Get the predicted class
            predicted_class_idx = np.argmax(probabilities)
            confidence = float(probabilities[predicted_class_idx])
            
            # Convert back to intent label
            intent = self.model.classes_[predicted_class_idx]
            
            # Extract basic entities
            entities = self._extract_entities(text, intent)
            
            logger.debug(f"Optimized classifier: '{text}' -> {intent} (confidence: {confidence:.3f})")
            
            return intent, entities, confidence
            
        except Exception as e:
            logger.error(f"Error in optimized classification: {e}")
            return "other_request", {}, 0.1
    
    def _extract_entities(self, text: str, intent: str) -> Dict[str, Any]:
        """Extract entities based on the classified intent"""
        entities = {}
        text_lower = text.lower()
        
        # Extract common entities
        if 'phone' in text_lower or 'number' in text_lower:
            entities['contact_method'] = 'phone'
        elif 'email' in text_lower:
            entities['contact_method'] = 'email'
        
        # Intent-specific entity extraction
        if intent == 'agent_availability':
            if 'urgent' in text_lower or 'emergency' in text_lower:
                entities['urgency'] = 'high'
            elif 'when' in text_lower:
                entities['query_type'] = 'availability'
        
        elif intent == 'technical_support':
            if 'error' in text_lower or 'bug' in text_lower:
                entities['issue_type'] = 'error'
            elif 'slow' in text_lower or 'performance' in text_lower:
                entities['issue_type'] = 'performance'
        
        elif intent == 'information_request':
            if 'hours' in text_lower or 'time' in text_lower:
                entities['info_type'] = 'hours'
            elif 'location' in text_lower or 'address' in text_lower:
                entities['info_type'] = 'location'
        
        return entities
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        if not self.is_loaded:
            return {"loaded": False, "error": "Model not loaded"}
        
        return {
            "loaded": True,
            "model_path": self.model_path,
            "model_type": type(self.model).__name__,
            "vectorizer_type": type(self.vectorizer).__name__,
            "num_classes": len(self.model.classes_),
            "classes": list(self.model.classes_),
            "accuracy": f"{self.accuracy:.1%}"
        }