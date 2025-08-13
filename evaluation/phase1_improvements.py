import os
import sys
import json
import re
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from collections import defaultdict
import time

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.intent_mapper import IntentMapper
from evaluation.enhanced_training_generator import EnhancedTrainingGenerator, TrainingExample
from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier

class Phase1ImprovedClassifier:
    """
    Phase 1 Improvements: Immediate high-impact enhancements
    - Enhanced domain-specific training data
    - Improved intent mapping with confidence weighting
    - Better pattern matching with context awareness
    - Optimized confidence scoring
    """
    
    def __init__(self):
        self.intent_mapper = IntentMapper()
        self.training_generator = EnhancedTrainingGenerator()
        
        # Enhanced intent patterns with domain-specific improvements
        self.enhanced_patterns = {
            "greeting": {
                "primary": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"],
                "secondary": ["greetings", "howdy", "what's up", "how are you", "morning", "afternoon"],
                "context": ["calling", "reaching out", "contacting"],
                "weight": 1.0,
                "confidence_boost": 0.1
            },
            "goodbye": {
                "primary": ["goodbye", "bye", "farewell", "see you", "take care", "thanks bye"],
                "secondary": ["later", "peace", "have a good", "talk to you", "signing off"],
                "context": ["ending", "finished", "done", "complete"],
                "weight": 1.0,
                "confidence_boost": 0.1
            },
            "agent_availability": {
                "primary": ["speak to", "talk to", "agent", "representative", "human", "person"],
                "secondary": ["someone", "connect me", "transfer me", "real person", "customer service"],
                "context": ["available", "free", "help me", "assist", "support"],
                "weight": 1.3,  # Higher weight for critical intent
                "confidence_boost": 0.15
            },
            "appointment_booking": {
                "primary": ["appointment", "schedule", "book", "meeting", "reservation"],
                "secondary": ["visit", "consultation", "session", "time slot", "available"],
                "context": ["when", "time", "date", "calendar", "tomorrow", "next week"],
                "weight": 1.2,
                "confidence_boost": 0.12
            },
            "message_taking": {
                "primary": ["message", "voicemail", "tell them", "let them know"],
                "secondary": ["pass along", "relay", "inform", "callback", "call back"],
                "context": ["not available", "busy", "out", "away", "later"],
                "weight": 1.1,
                "confidence_boost": 0.1
            },
            "information_request": {
                "primary": ["what", "how", "when", "where", "why", "information", "details"],
                "secondary": ["tell me", "explain", "clarify", "understand", "know about"],
                "context": ["hours", "location", "price", "cost", "service", "product"],
                "weight": 1.0,
                "confidence_boost": 0.08
            },
            "complaint": {
                "primary": ["complaint", "problem", "issue", "wrong", "error", "dissatisfied"],
                "secondary": ["unhappy", "frustrated", "disappointed", "terrible", "awful"],
                "context": ["not working", "broken", "failed", "poor service", "unacceptable"],
                "weight": 1.25,  # Important for customer service
                "confidence_boost": 0.15
            },
            "technical_support": {
                "primary": ["technical", "tech", "computer", "software", "hardware", "system"],
                "secondary": ["not working", "broken", "error", "bug", "crash", "freeze"],
                "context": ["help", "fix", "repair", "troubleshoot", "support"],
                "weight": 1.2,
                "confidence_boost": 0.12
            },
            "emergency": {
                "primary": ["emergency", "urgent", "immediate", "asap", "critical"],
                "secondary": ["help", "now", "quickly", "fast", "right away"],
                "context": ["serious", "important", "can't wait", "time sensitive"],
                "weight": 1.5,  # Highest priority
                "confidence_boost": 0.2
            }
        }
        
        # Domain-specific entity patterns
        self.entity_patterns = {
            "time": r"\b(?:morning|afternoon|evening|tonight|today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d{1,2}:\d{2}|\d{1,2}\s*(?:am|pm))\b",
            "date": r"\b(?:today|tomorrow|yesterday|\d{1,2}/\d{1,2}|\d{1,2}-\d{1,2}|next\s+week|this\s+week)\b",
            "person": r"\b(?:agent|representative|manager|supervisor|technician|specialist)\b",
            "department": r"\b(?:billing|sales|support|technical|customer\s+service|accounting)\b",
            "urgency": r"\b(?:urgent|emergency|asap|immediately|right\s+away|critical)\b"
        }
        
        # Load enhanced training data
        self.enhanced_training_data = self._load_enhanced_training_data()
        
    def _load_enhanced_training_data(self) -> List[TrainingExample]:
        """Load or generate enhanced training data for better accuracy."""
        cache_file = "evaluation_results/enhanced_training_data.json"
        
        if os.path.exists(cache_file):
            print("📁 Loading enhanced training data from cache...")
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return [TrainingExample(**item) for item in data['examples']]
        else:
            print("🔄 Generating enhanced training data...")
            examples = self.training_generator.generate_comprehensive_dataset(examples_per_intent=150)
            self.training_generator.save_training_data(examples, cache_file)
            return examples
    
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Enhanced intent classification with improved accuracy."""
        text_lower = text.lower().strip()
        
        # Multi-stage classification
        scores = defaultdict(float)
        method_details = []
        
        # Stage 1: Enhanced pattern matching
        pattern_scores = self._enhanced_pattern_matching(text_lower)
        for intent, score in pattern_scores.items():
            scores[intent] += score * 0.4  # 40% weight
            if score > 0:
                method_details.append(f"pattern_{intent}")
        
        # Stage 2: Context-aware scoring
        context_scores = self._context_aware_scoring(text_lower)
        for intent, score in context_scores.items():
            scores[intent] += score * 0.3  # 30% weight
            if score > 0:
                method_details.append(f"context_{intent}")
        
        # Stage 3: Entity-based enhancement
        entity_scores = self._entity_based_scoring(text_lower)
        for intent, score in entity_scores.items():
            scores[intent] += score * 0.2  # 20% weight
            if score > 0:
                method_details.append(f"entity_{intent}")
        
        # Stage 4: Training data similarity
        similarity_scores = self._training_similarity_scoring(text_lower)
        for intent, score in similarity_scores.items():
            scores[intent] += score * 0.1  # 10% weight
            if score > 0:
                method_details.append(f"similarity_{intent}")
        
        # Determine best intent
        if not scores:
            return {
                'intent': 'information_request',
                'confidence': 0.3,
                'method': 'fallback',
                'details': 'No patterns matched, using default'
            }
        
        best_intent = max(scores.keys(), key=lambda k: scores[k])
        confidence = min(scores[best_intent], 1.0)
        
        # Apply confidence boost
        if best_intent in self.enhanced_patterns:
            confidence += self.enhanced_patterns[best_intent].get('confidence_boost', 0)
            confidence = min(confidence, 1.0)
        
        return {
            'intent': best_intent,
            'confidence': confidence,
            'method': 'enhanced_multi_stage',
            'details': f"Stages: {', '.join(set(method_details))}",
            'scores': dict(scores)
        }
    
    def _enhanced_pattern_matching(self, text: str) -> Dict[str, float]:
        """Enhanced pattern matching with weighted scoring."""
        scores = defaultdict(float)
        
        for intent, patterns in self.enhanced_patterns.items():
            intent_score = 0.0
            weight = patterns.get('weight', 1.0)
            
            # Primary patterns (higher weight)
            for pattern in patterns['primary']:
                if pattern in text:
                    intent_score += 0.8 * weight
            
            # Secondary patterns (medium weight)
            for pattern in patterns['secondary']:
                if pattern in text:
                    intent_score += 0.5 * weight
            
            # Context patterns (lower weight but important)
            for pattern in patterns.get('context', []):
                if pattern in text:
                    intent_score += 0.3 * weight
            
            if intent_score > 0:
                scores[intent] = min(intent_score, 1.0)
        
        return scores
    
    def _context_aware_scoring(self, text: str) -> Dict[str, float]:
        """Context-aware scoring based on surrounding words."""
        scores = defaultdict(float)
        words = text.split()
        
        # Question indicators
        question_words = ['what', 'how', 'when', 'where', 'why', 'can', 'could', 'would']
        if any(word in words for word in question_words):
            scores['information_request'] += 0.3
        
        # Urgency indicators
        urgency_words = ['urgent', 'emergency', 'asap', 'immediately', 'now', 'quickly']
        if any(word in words for word in urgency_words):
            scores['emergency'] += 0.4
            scores['agent_availability'] += 0.2
        
        # Politeness indicators
        polite_words = ['please', 'thank you', 'thanks', 'appreciate']
        if any(word in words for word in polite_words):
            # Boost all scores slightly for polite requests
            for intent in scores:
                scores[intent] += 0.1
        
        # Time-related context
        time_words = ['schedule', 'appointment', 'time', 'when', 'available']
        if any(word in words for word in time_words):
            scores['appointment_booking'] += 0.3
        
        return scores
    
    def _entity_based_scoring(self, text: str) -> Dict[str, float]:
        """Entity-based scoring using regex patterns."""
        scores = defaultdict(float)
        
        for entity_type, pattern in self.entity_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                if entity_type == 'time' or entity_type == 'date':
                    scores['appointment_booking'] += 0.3
                elif entity_type == 'person' or entity_type == 'department':
                    scores['agent_availability'] += 0.3
                elif entity_type == 'urgency':
                    scores['emergency'] += 0.4
        
        return scores
    
    def _training_similarity_scoring(self, text: str) -> Dict[str, float]:
        """Score based on similarity to training examples."""
        scores = defaultdict(float)
        
        # Simple word overlap similarity with training data
        text_words = set(text.split())
        
        for example in self.enhanced_training_data[:100]:  # Sample for performance
            example_words = set(example.text.lower().split())
            overlap = len(text_words.intersection(example_words))
            
            if overlap > 0:
                similarity = overlap / max(len(text_words), len(example_words))
                scores[example.intent] += similarity * 0.5
        
        return scores
    
    def classify_intent_and_extract_entities(self, text: str) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
        """Classify intent and extract entities."""
        intent_result = self.classify_intent(text)
        
        # Extract entities
        entities = {}
        for entity_type, pattern in self.entity_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities[entity_type] = matches
        
        return intent_result, entities

class Phase1EnsembleClassifier:
    """
    Enhanced ensemble classifier combining multiple improved models
    with intelligent weighting and confidence calibration.
    """
    
    def __init__(self, rate_limit_delay: float = 1.0):
        self.phase1_classifier = Phase1ImprovedClassifier()
        self.enhanced_nlu = EnhancedIntentClassifier()
        self.rate_limit_delay = rate_limit_delay
        
        # Model weights based on expected performance
        self.model_weights = {
            'phase1': 0.4,      # New improved classifier
            'enhanced_nlu': 0.35, # Existing enhanced NLU
            'consensus': 0.25    # Consensus bonus
        }
        
    def classify_intent(self, text: str) -> Dict[str, Any]:
        """Enhanced ensemble classification with intelligent weighting."""
        results = {}
        
        # Get predictions from all models
        try:
            results['phase1'] = self.phase1_classifier.classify_intent(text)
        except Exception as e:
            print(f"⚠️ Phase1 classifier error: {e}")
            results['phase1'] = {'intent': 'information_request', 'confidence': 0.1}
        
        try:
            intent, entities, confidence = self.enhanced_nlu.classify_intent_and_extract_entities(text)
            results['enhanced_nlu'] = {
                'intent': intent,
                'confidence': confidence,
                'method': 'enhanced_nlu',
                'entities': entities
            }
        except Exception as e:
            print(f"⚠️ Enhanced NLU error: {e}")
            results['enhanced_nlu'] = {'intent': 'information_request', 'confidence': 0.1}
        
        # Apply rate limiting
        time.sleep(self.rate_limit_delay)
        
        # Intelligent ensemble logic
        intent_scores = defaultdict(float)
        
        for model_name, result in results.items():
            intent = result['intent']
            confidence = result['confidence']
            weight = self.model_weights.get(model_name, 0.1)
            
            intent_scores[intent] += confidence * weight
        
        # Consensus bonus: if multiple models agree, boost confidence
        intents = [result['intent'] for result in results.values()]
        if len(set(intents)) < len(intents):  # Some agreement
            most_common_intent = max(set(intents), key=intents.count)
            intent_scores[most_common_intent] += self.model_weights['consensus']
        
        # Determine final prediction
        if not intent_scores:
            return {
                'intent': 'information_request',
                'confidence': 0.3,
                'method': 'ensemble_fallback',
                'model_results': results
            }
        
        best_intent = max(intent_scores.keys(), key=lambda k: intent_scores[k])
        final_confidence = min(intent_scores[best_intent], 1.0)
        
        return {
            'intent': best_intent,
            'confidence': final_confidence,
            'method': 'phase1_ensemble',
            'model_results': results,
            'ensemble_scores': dict(intent_scores)
        }
    
    def classify_intent_and_extract_entities(self, text: str) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
        """Classify intent and extract entities using ensemble approach."""
        intent_result = self.classify_intent(text)
        
        # Use Phase1 classifier for entity extraction (most advanced)
        _, entities = self.phase1_classifier.classify_intent_and_extract_entities(text)
        
        return intent_result, entities

def run_phase1_evaluation(test_cases: List[str] = None) -> Dict[str, Any]:
    """
    Run Phase 1 evaluation to demonstrate improvements.
    """
    if test_cases is None:
        test_cases = [
            "Hello, I need to schedule an appointment for tomorrow morning",
            "Can I speak to someone about my billing issue please?",
            "I have an urgent complaint about your service",
            "What are your business hours?",
            "This is an emergency! I need help immediately",
            "Please tell them I called and will call back later",
            "Transfer me to technical support",
            "My computer system crashed and I need assistance",
            "Thank you for your help, goodbye",
            "I want to book a consultation for next week"
        ]
    
    print("🚀 Phase 1 Improvements Evaluation")
    print("=" * 50)
    
    # Initialize classifiers
    phase1_classifier = Phase1ImprovedClassifier()
    ensemble_classifier = Phase1EnsembleClassifier(rate_limit_delay=0.1)  # Fast for testing
    
    results = {
        'test_cases': len(test_cases),
        'phase1_results': [],
        'ensemble_results': [],
        'improvements': []
    }
    
    for i, text in enumerate(test_cases, 1):
        print(f"\n📝 Test {i}: '{text}'")
        print("-" * 40)
        
        # Phase 1 classifier
        try:
            phase1_result = phase1_classifier.classify_intent(text)
            results['phase1_results'].append(phase1_result)
            print(f"Phase1    → {phase1_result['intent']:20} ({phase1_result['confidence']:.1%}) [{phase1_result['method']}]")
        except Exception as e:
            print(f"Phase1    → ERROR: {e}")
            results['phase1_results'].append({'error': str(e)})
        
        # Ensemble classifier
        try:
            ensemble_result = ensemble_classifier.classify_intent(text)
            results['ensemble_results'].append(ensemble_result)
            print(f"Ensemble  → {ensemble_result['intent']:20} ({ensemble_result['confidence']:.1%}) [{ensemble_result['method']}]")
        except Exception as e:
            print(f"Ensemble  → ERROR: {e}")
            results['ensemble_results'].append({'error': str(e)})
    
    # Calculate improvements
    phase1_avg_confidence = np.mean([r.get('confidence', 0) for r in results['phase1_results'] if 'confidence' in r])
    ensemble_avg_confidence = np.mean([r.get('confidence', 0) for r in results['ensemble_results'] if 'confidence' in r])
    
    results['improvements'] = [
        f"Enhanced pattern matching with context awareness",
        f"Multi-stage classification pipeline",
        f"Domain-specific training data integration",
        f"Intelligent ensemble weighting",
        f"Average Phase1 confidence: {phase1_avg_confidence:.1%}",
        f"Average Ensemble confidence: {ensemble_avg_confidence:.1%}"
    ]
    
    print("\n📊 PHASE 1 IMPROVEMENTS SUMMARY")
    print("=" * 35)
    for improvement in results['improvements']:
        print(f"✅ {improvement}")
    
    return results

if __name__ == "__main__":
    # Run Phase 1 evaluation
    evaluation_results = run_phase1_evaluation()
    
    # Save results
    output_file = "evaluation_results/phase1_improvements_results.json"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Results saved to: {output_file}")
    print("\n🎯 Phase 1 improvements ready for production testing!")