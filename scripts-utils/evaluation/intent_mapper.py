from typing import Dict, List, Tuple, Optional
import re

# Mapping from current model intents to established benchmark intents
INTENT_MAPPING = {
    # Current model -> Benchmark intent
    "greeting": "greeting",
    "goodbye": "goodbye",
    "speak_to_agent": "agent_availability",
    "appointment": "appointment_booking",
    "leave_message": "message_taking",
    "ask_hours": "information_request",
    "general_inquiry": "information_request",
    "product_inquiry": "information_request",
    "complaint": "complaint",
    "pricing": "information_request",
    "location": "information_request",
    "thank_you": "goodbye",  # Often used as conversation ender
    "confirm": "agent_availability",  # Usually confirms wanting to speak to someone
    "deny": "goodbye",  # Usually means ending conversation
    "other_request": "information_request"
}

# Reverse mapping for converting benchmark intents to model intents
BENCHMARK_TO_MODEL_MAPPING = {
    "greeting": "greeting",
    "goodbye": "goodbye",
    "agent_availability": "speak_to_agent",
    "appointment_booking": "appointment",
    "message_taking": "leave_message",
    "information_request": "general_inquiry",
    "complaint": "complaint",
    "transfer_request": "speak_to_agent",  # Similar to agent availability
    "technical_support": "general_inquiry",  # General inquiry category
    "emergency": "speak_to_agent"  # Emergency should route to agent
}

# MASSIVE to Call Assistant Intent Mapping
MASSIVE_INTENT_MAPPING = {
    # Greeting and social
    'general_greet': 'greeting',
    'general_quirky': 'greeting',
    'general_joke': 'greeting',
    
    # Agent/Support requests
    'qa_factoid': 'speak_to_agent',
    'qa_definition': 'speak_to_agent', 
    'qa_maths': 'speak_to_agent',
    'qa_currency': 'speak_to_agent',
    'qa_stock': 'speak_to_agent',
    
    # Information requests
    'weather_query': 'general_inquiry',
    'news_query': 'general_inquiry',
    'transport_query': 'general_inquiry',
    'transport_traffic': 'general_inquiry',
    'datetime_query': 'general_inquiry',
    'datetime_convert': 'general_inquiry',
    
    # Appointments and calendar
    'calendar_query': 'appointment',
    'calendar_set': 'appointment',
    'calendar_remove': 'appointment',
    
    # Email and communication
    'email_query': 'leave_message',
    'email_sendemail': 'leave_message',
    'email_querycontact': 'leave_message',
    'email_addcontact': 'leave_message',
    
    # Lists and tasks
    'lists_query': 'general_inquiry',
    'lists_createoradd': 'general_inquiry',
    'lists_remove': 'general_inquiry',
    
    # Recommendations
    'recommendation_events': 'general_inquiry',
    'recommendation_movies': 'general_inquiry',
    'recommendation_locations': 'general_inquiry',
    
    # Transport and travel
    'transport_taxi': 'general_inquiry',
    'transport_ticket': 'general_inquiry',
    
    # Food and ordering
    'takeaway_query': 'general_inquiry',
    'takeaway_order': 'general_inquiry',
    'cooking_query': 'general_inquiry',
    'cooking_recipe': 'general_inquiry',
    
    # Social media
    'social_query': 'general_inquiry',
    'social_post': 'general_inquiry',
    
    # Alarms and reminders
    'alarm_query': 'general_inquiry',
    'alarm_set': 'general_inquiry',
    'alarm_remove': 'general_inquiry'
}

class IntentMapper:
    """
    Maps between different intent naming conventions and provides
    fuzzy matching for similar intents.
    """
    
    def __init__(self):
        self.intent_mapping = INTENT_MAPPING
        self.benchmark_mapping = BENCHMARK_TO_MODEL_MAPPING
        self.massive_mapping = MASSIVE_INTENT_MAPPING
        
    def map_to_benchmark(self, model_intent: str) -> str:
        """
        Map a model intent to benchmark intent.
        
        Args:
            model_intent: Intent from the current model
            
        Returns:
            Corresponding benchmark intent
        """
        return self.intent_mapping.get(model_intent, "information_request")
    
    def map_to_model(self, benchmark_intent: str) -> str:
        """
        Map a benchmark intent to model intent.
        
        Args:
            benchmark_intent: Intent from benchmark dataset
            
        Returns:
            Corresponding model intent
        """
        return self.benchmark_mapping.get(benchmark_intent, "general_inquiry")
    
    def map_massive_intent(self, massive_intent: str) -> Optional[str]:
        """
        Map a MASSIVE intent to call assistant intent.
        
        Args:
            massive_intent: Intent from MASSIVE dataset
            
        Returns:
            Corresponding call assistant intent or None if not relevant
        """
        return self.massive_mapping.get(massive_intent)
    
    def fuzzy_match_intent(self, predicted_intent: str, expected_intent: str, threshold: float = 0.7) -> bool:
        """
        Check if predicted intent matches expected intent with fuzzy matching.
        
        Args:
            predicted_intent: Intent predicted by model
            expected_intent: Expected benchmark intent
            threshold: Similarity threshold (0.0 to 1.0)
            
        Returns:
            True if intents match (exactly or fuzzily)
        """
        # Exact match
        if predicted_intent == expected_intent:
            return True
            
        # Map predicted to benchmark and check
        mapped_predicted = self.map_to_benchmark(predicted_intent)
        if mapped_predicted == expected_intent:
            return True
            
        # Check for partial matches
        similarity_score = self._calculate_similarity(predicted_intent, expected_intent)
        return similarity_score >= threshold
    
    def _calculate_similarity(self, intent1: str, intent2: str) -> float:
        """
        Calculate similarity between two intent strings.
        
        Args:
            intent1: First intent string
            intent2: Second intent string
            
        Returns:
            Similarity score between 0.0 and 1.0
        """
        # Simple word-based similarity
        words1 = set(intent1.lower().replace('_', ' ').split())
        words2 = set(intent2.lower().replace('_', ' ').split())
        
        if not words1 or not words2:
            return 0.0
            
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def get_all_mappings(self) -> Dict[str, str]:
        """
        Get all intent mappings.
        
        Returns:
            Dictionary of all intent mappings
        """
        return self.intent_mapping.copy()
    
    def validate_mapping(self, test_cases: List[Tuple[str, str]]) -> Dict[str, float]:
        """
        Validate mapping accuracy with test cases.
        
        Args:
            test_cases: List of (model_intent, expected_benchmark_intent) tuples
            
        Returns:
            Validation metrics
        """
        correct = 0
        total = len(test_cases)
        
        for model_intent, expected_benchmark in test_cases:
            mapped = self.map_to_benchmark(model_intent)
            if mapped == expected_benchmark:
                correct += 1
        
        accuracy = correct / total if total > 0 else 0.0
        
        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'error_rate': 1.0 - accuracy
        }

# Global mapper instance
intent_mapper = IntentMapper()

# Test the mapping
if __name__ == "__main__":
    mapper = IntentMapper()
    
    # Test cases
    test_mappings = [
        ("greeting", "greeting"),
        ("speak_to_agent", "agent_availability"),
        ("appointment", "appointment_booking"),
        ("leave_message", "message_taking"),
        ("complaint", "complaint"),
        ("goodbye", "goodbye")
    ]
    
    print("🔄 Intent Mapping Test")
    print("=" * 30)
    
    for model_intent, expected_benchmark in test_mappings:
        mapped = mapper.map_to_benchmark(model_intent)
        is_correct = mapped == expected_benchmark
        status = "✅" if is_correct else "❌"
        
        print(f"{status} {model_intent} -> {mapped} (expected: {expected_benchmark})")
    
    # Validate mapping
    validation = mapper.validate_mapping(test_mappings)
    print(f"\n📊 Mapping Accuracy: {validation['accuracy']:.1%} ({validation['correct']}/{validation['total']})")
    
    # Test fuzzy matching
    print("\n🔍 Fuzzy Matching Test")
    print("-" * 30)
    
    fuzzy_tests = [
        ("speak_to_agent", "agent_availability"),
        ("appointment", "appointment_booking"),
        ("general_inquiry", "information_request")
    ]
    
    for predicted, expected in fuzzy_tests:
        is_match = mapper.fuzzy_match_intent(predicted, expected)
        status = "✅" if is_match else "❌"
        print(f"{status} '{predicted}' matches '{expected}': {is_match}")