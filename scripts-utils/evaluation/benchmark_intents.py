import json
from typing import Dict, List, Any
from datetime import datetime

# Established intent categories with examples and thresholds
ESTABLISHED_INTENTS = {
    "greeting": {
        "description": "User greets the assistant or starts conversation",
        "examples": [
            # Standard greetings
            "Hello",
            "Hi there",
            "Good morning",
            "Hey",
            "How are you?",
            "Good afternoon",
            "Good evening",
            "Greetings",
            "Hi",
            "Hello there",
            # Casual variations
            "Hey there",
            "What's up",
            "How's it going",
            "Howdy",
            "Yo",
            "Sup",
            "Hiya",
            "Morning",
            "Afternoon",
            "Evening",
            # Formal variations
            "Good day",
            "Salutations",
            "How do you do",
            "Pleased to meet you",
            # Phone-specific
            "Hello, is this",
            "Hi, I'm calling about",
            "Good morning, this is",
            "Hello, I'd like to",
            "Hi there, I need",
            "Good afternoon, can you",
            # International variations
            "Bonjour",
            "Hola",
            "Guten Tag",
            "Ciao",
            "Konnichiwa"
        ],
        "confidence_threshold": 0.8,
        "priority": "high"
    },
    "agent_availability": {
        "description": "User asks about agent availability or wants to speak to someone",
        "examples": [
            # Direct requests
            "Is anyone available?",
            "Can I speak to an agent?",
            "Is there someone I can talk to?",
            "I need to speak with someone",
            "Can you connect me to a person?",
            "Is anyone there?",
            "I want to talk to a human",
            "Can I get help from someone?",
            "I need to talk to a person",
            "Transfer me to an agent",
            "Can I speak to a representative?",
            "I want to talk to someone",
            "Connect me to a human",
            # Polite variations
            "May I please speak with someone?",
            "Could you connect me to an agent?",
            "Would it be possible to speak to a person?",
            "I'd like to speak with someone",
            # Urgent variations
            "I need to speak to someone immediately",
            "Can someone help me right now?",
            "I need immediate assistance",
            "Is there anyone who can help me?",
            # Specific requests
            "Can I talk to a manager?",
            "I need to speak to a supervisor",
            "Is there a human I can talk to?",
            "Can you get me a real person?",
            # Frustrated variations
            "I don't want to talk to a machine",
            "I need a real person",
            "This automated system isn't helping",
            "Can I please talk to someone?",
            # Professional variations
            "I'd like to speak with a representative",
            "May I be connected to an agent?",
            "Could you transfer me to customer service?"
        ],
        "confidence_threshold": 0.85,
        "priority": "high"
    },
    "appointment_booking": {
        "description": "User wants to schedule or book an appointment",
        "examples": [
            # Standard booking
            "I want to book an appointment",
            "Schedule a meeting",
            "Can I make an appointment?",
            "I need to schedule something",
            "Book me a slot",
            "Set up an appointment",
            "I'd like to schedule a consultation",
            "Reserve a time slot",
            "Can I book a meeting?",
            "I need to make an appointment",
            "Schedule me for tomorrow",
            "Book an appointment",
            "I'd like to set up a meeting",
            "Can we schedule something?",
            "I need to see someone",
            # Specific timing
            "Can I schedule for next week?",
            "I need an appointment today",
            "What's your earliest availability?",
            "Can I book for this afternoon?",
            "I need to schedule for Monday",
            "What times are available?",
            # Service-specific
            "I need a consultation",
            "Can I book a service appointment?",
            "I'd like to schedule a checkup",
            "Can I make a reservation?",
            "I need to book a session",
            "Can I schedule a visit?",
            # Urgent booking
            "I need an emergency appointment",
            "Can I get in today?",
            "Do you have any cancellations?",
            "I need to be seen urgently",
            # Rescheduling
            "I need to reschedule my appointment",
            "Can I change my booking?",
            "I need to move my appointment",
            "Can we reschedule?",
            # Group bookings
            "Can I book for multiple people?",
            "I need to schedule for my family",
            "Can I make a group appointment?"
        ],
        "confidence_threshold": 0.9,
        "priority": "high"
    },
    "message_taking": {
        "description": "User wants to leave a message for someone",
        "examples": [
            # Standard message requests
            "Can you give them a message?",
            "Leave a message",
            "I want to leave a message",
            "Can you tell them something?",
            "Pass along a message",
            "I have a message",
            "Please relay this message",
            "Can you take a message?",
            "Can I leave a message?",
            "Please take a message",
            "I want to leave a voicemail",
            "Can you pass along a message?",
            "Tell them I called",
            "Please let them know I called",
            # Specific message content
            "Tell them I'll call back",
            "Let them know I stopped by",
            "Please tell them it's urgent",
            "Can you tell them I need to reschedule?",
            "Let them know I'm running late",
            "Tell them I'll be there tomorrow",
            # Detailed messages
            "I need to leave a detailed message",
            "Can you take down some information?",
            "I have important information to pass along",
            "Please write this down",
            # Callback requests
            "Can they call me back?",
            "Please have them return my call",
            "Tell them to call me when they get in",
            "I need a callback",
            # Contact information
            "Here's my number for them to call",
            "My contact information is",
            "They can reach me at",
            "Please give them my details",
            # Polite variations
            "Would you mind taking a message?",
            "Could you please pass along a message?",
            "If you don't mind, I'd like to leave a message"
        ],
        "confidence_threshold": 0.8,
        "priority": "medium"
    },
    "information_request": {
        "description": "User asks for general information about services, hours, etc.",
        "examples": [
            # Hours and availability
            "What are your hours?",
            "When are you open?",
            "Are you open today?",
            "What time do you close?",
            "When do you open?",
            "Are you open on weekends?",
            # Location and contact
            "What's your address?",
            "Where are you located?",
            "How do I get there?",
            "What's your phone number?",
            "How can I contact you?",
            "What's your email?",
            # Pricing and costs
            "How much does it cost?",
            "What are your prices?",
            "What's the fee?",
            "How much do you charge?",
            "What's the cost for?",
            "Do you have a price list?",
            "What are your rates?",
            # Services and products
            "What services do you offer?",
            "Can you tell me about your products?",
            "What do you specialize in?",
            "What can you help me with?",
            "Do you offer?",
            "Can you provide?",
            "What's available?",
            "Can you tell me about your company?",
            "Do you have a website?",
            # General inquiries
            "I have a question",
            "I need some information",
            "Can you help me understand?",
            "I'm looking for information about",
            "Could you explain?",
            "I'd like to know more about",
            # Specific information
            "Do you accept insurance?",
            "What payment methods do you take?",
            "Do you offer discounts?",
            "What's your cancellation policy?",
            "Are there any requirements?",
            "What do I need to bring?",
            # Comparison shopping
            "How do you compare to?",
            "What makes you different?",
            "Why should I choose you?",
            "What are your advantages?"
        ],
        "confidence_threshold": 0.8,
        "priority": "medium"
    },
    "complaint": {
        "description": "User expresses dissatisfaction or has a complaint",
        "examples": [
            # Direct complaints
            "I have a complaint",
            "I'm not satisfied",
            "This is unacceptable",
            "I want to file a complaint",
            "I'm unhappy with the service",
            "This is terrible",
            "I'm disappointed",
            "Something went wrong",
            "I'm very disappointed",
            "This service is terrible",
            "I'm not happy",
            "I have a problem",
            # Specific issues
            "Your staff was rude",
            "I was overcharged",
            "The service was poor",
            "I didn't get what I paid for",
            "This is not what I expected",
            "I was treated badly",
            "The quality is terrible",
            "This is defective",
            # Emotional expressions
            "I'm furious",
            "I'm extremely upset",
            "This is ridiculous",
            "I can't believe this",
            "This is outrageous",
            "I'm fed up",
            "I'm disgusted",
            "This is a joke",
            "I'm livid",
            # Formal complaints
            "I'd like to file a formal complaint",
            "I want to speak to a manager",
            "I need to report a problem",
            "This needs to be escalated",
            "I want to make an official complaint",
            "I need to document this issue",
            # Refund/resolution requests
            "I want my money back",
            "I demand a refund",
            "This needs to be fixed",
            "I want compensation",
            "You need to make this right",
            "I expect a resolution",
            "Something needs to be done",
            # Threatening language
            "I'll take my business elsewhere",
            "I'll never come back",
            "I'm going to leave a bad review",
            "I'll report this"
        ],
        "confidence_threshold": 0.9,
        "priority": "high"
    },
    "transfer_request": {
        "description": "User wants to be transferred to a specific department or person",
        "examples": [
            # Department transfers
            "Transfer me to sales",
            "Can you connect me to support?",
            "I need to speak to a manager",
            "Put me through to billing",
            "Connect me to technical support",
            "I want to talk to customer service",
            "Transfer me to the right department",
            "Can you route me to someone else?",
            "Transfer me to billing",
            "Can you connect me to sales?",
            "I need to speak to technical support",
            "Put me through to customer service",
            "Connect me to the manager",
            "Transfer me to another department",
            "I need to talk to someone in accounting",
            "Can you transfer this call?",
            # Specific person requests
            "Can I speak to John?",
            "Is Sarah available?",
            "I need to talk to my account manager",
            "Can you connect me to Dr. Smith?",
            "I need to speak with my representative",
            # Polite transfer requests
            "Could you please transfer me to?",
            "Would it be possible to connect me to?",
            "May I be transferred to?",
            "I'd like to speak with someone in",
            # Urgent transfers
            "I need to be transferred immediately",
            "This is urgent, transfer me to",
            "Can you quickly connect me to?",
            "I need immediate transfer to",
            # Specific departments
            "Connect me to human resources",
            "Transfer me to the IT department",
            "I need to speak to legal",
            "Put me through to marketing",
            "Connect me to the finance department",
            "Transfer me to operations",
            # External transfers
            "Can you transfer me to your partner company?",
            "I need to speak to your vendor",
            "Connect me to your headquarters",
            "Transfer me to the main office"
        ],
        "confidence_threshold": 0.85,
        "priority": "high"
    },
    "goodbye": {
        "description": "User ends the conversation or says goodbye",
        "examples": [
            # Standard goodbyes
            "Thank you, goodbye",
            "Have a nice day",
            "Bye",
            "See you later",
            "Thanks for your help",
            "That's all, thank you",
            "I'm done",
            "Talk to you later",
            "Goodbye",
            "Thanks, bye",
            "Have a good day",
            "Farewell",
            "Take care",
            "Catch you later",
            # Casual variations
            "Later",
            "Peace",
            "See ya",
            "Bye bye",
            "Cya",
            "Adios",
            "Until next time",
            "So long",
            "Cheerio",
            "Toodles",
            # Formal variations
            "Thank you for your time",
            "I appreciate your help",
            "Have a wonderful day",
            "Thank you and goodbye",
            # Gratitude + goodbye
            "Thanks for everything",
            "Thank you so much, bye",
            "I appreciate it, goodbye",
            "Thanks for your help, bye",
            # Phone-specific
            "I'll hang up now",
            "That's all I needed, thanks",
            "Perfect, thank you, goodbye",
            "Alright, I'll let you go"
        ],
        "confidence_threshold": 0.8,
        "priority": "medium"
    },
    "emergency": {
        "description": "User has an urgent or emergency situation",
        "examples": [
            # Direct emergency statements
            "This is an emergency",
            "I need help immediately",
            "Urgent assistance needed",
            "This is critical",
            "Emergency situation",
            "I need immediate help",
            "This can't wait",
            "Priority issue",
            "I need help right now",
            "This is urgent",
            "Critical issue",
            "Emergency call",
            # Medical emergencies
            "Someone is hurt",
            "Medical emergency",
            "Call 911",
            "Someone collapsed",
            "Heart attack",
            "Stroke",
            "Accident",
            # Safety emergencies
            "Fire",
            "Gas leak",
            "Break-in",
            "Robbery",
            "Assault",
            "Someone is in danger",
            "Safety emergency",
            "Security issue",
            # Business emergencies
            "System is completely down",
            "Major outage",
            "Critical system failure",
            "Data breach",
            "Security breach",
            "Server crash",
            # Time-sensitive issues
            "This needs immediate attention",
            "Can't wait until tomorrow",
            "Time-critical issue",
            "Deadline emergency",
            "Urgent deadline",
            # Escalation language
            "This is critical",
            "Priority one issue",
            "Highest priority",
            "Escalate immediately",
            "Code red",
            "All hands on deck"
        ],
        "confidence_threshold": 0.95,
        "priority": "critical"
    },
    "technical_support": {
        "description": "User needs technical help or support",
        "examples": [
            # General tech issues
            "I'm having technical issues",
            "Something isn't working",
            "I need tech support",
            "There's a problem with the system",
            "I can't access my account",
            "The website is down",
            "I'm getting an error",
            "Help with technical problem",
            "There's a problem with my account",
            "I can't log in",
            "The system is down",
            "I need help with setup",
            "This feature isn't working",
            "I'm having computer problems",
            # Specific tech problems
            "My password isn't working",
            "I can't access my account",
            "The website won't load",
            "I'm getting an error message",
            "The app keeps crashing",
            "I can't connect to the internet",
            "My email isn't working",
            "The software won't install",
            # Device issues
            "My phone isn't working",
            "My computer is frozen",
            "The printer won't print",
            "My tablet won't turn on",
            "The screen is black",
            "I can't hear anything",
            # Software problems
            "The program keeps closing",
            "I can't save my work",
            "The application is slow",
            "I'm missing files",
            "The update failed",
            "I can't open this file",
            # Network issues
            "I can't connect to WiFi",
            "The internet is slow",
            "I keep getting disconnected",
            "The connection times out",
            # Setup and configuration
            "I need help setting up",
            "How do I configure this?",
            "I can't get this to work",
            "I need installation help",
            "Can you walk me through the setup?"
        ],
        "confidence_threshold": 0.85,
        "priority": "high"
    }
}

class BenchmarkDataGenerator:
    """
    Generates comprehensive benchmark datasets for model evaluation.
    """
    
    def __init__(self):
        self.established_intents = ESTABLISHED_INTENTS
    
    def generate_test_dataset(self, samples_per_intent: int = 5) -> List[Dict[str, Any]]:
        """
        Generate a balanced test dataset with examples from each intent.
        
        Args:
            samples_per_intent: Number of samples to include per intent
        
        Returns:
            List of test cases with text, expected_intent, and metadata
        """
        test_dataset = []
        
        for intent_name, intent_data in self.established_intents.items():
            examples = intent_data['examples']
            threshold = intent_data['confidence_threshold']
            priority = intent_data['priority']
            
            # Take up to samples_per_intent examples
            selected_examples = examples[:samples_per_intent]
            
            for example in selected_examples:
                test_case = {
                    'text': example,
                    'expected_intent': intent_name,
                    'confidence_threshold': threshold,
                    'priority': priority,
                    'description': intent_data['description']
                }
                test_dataset.append(test_case)
        
        return test_dataset
    
    def generate_edge_cases(self) -> List[Dict[str, Any]]:
        """
        Generate edge cases and challenging examples for robust testing.
        
        Returns:
            List of edge case test examples
        """
        edge_cases = [
            # Ambiguous cases
            {
                'text': "Hello, I need help",
                'expected_intent': "greeting",  # Could be greeting or agent_availability
                'confidence_threshold': 0.6,
                'priority': "medium",
                'description': "Ambiguous between greeting and help request",
                'category': "ambiguous"
            },
            {
                'text': "Hi, can someone help me book something?",
                'expected_intent': "appointment_booking",
                'confidence_threshold': 0.7,
                'priority': "medium",
                'description': "Mixed greeting and booking request",
                'category': "ambiguous"
            },
            
            # Very short inputs
            {
                'text': "Help",
                'expected_intent': "agent_availability",
                'confidence_threshold': 0.5,
                'priority': "low",
                'description': "Very short, ambiguous request",
                'category': "short"
            },
            {
                'text': "Book",
                'expected_intent': "appointment_booking",
                'confidence_threshold': 0.5,
                'priority': "low",
                'description': "Single word booking request",
                'category': "short"
            },
            
            # Long, complex inputs
            {
                'text': "Good morning, I hope you're having a great day. I was wondering if it would be possible for me to schedule an appointment sometime next week, preferably in the afternoon if that works with your schedule.",
                'expected_intent': "appointment_booking",
                'confidence_threshold': 0.8,
                'priority': "medium",
                'description': "Long, polite booking request",
                'category': "complex"
            },
            
            # Misspellings and typos
            {
                'text': "Helo, can i speek to somone?",
                'expected_intent': "agent_availability",
                'confidence_threshold': 0.7,
                'priority': "medium",
                'description': "Request with spelling errors",
                'category': "typos"
            },
            {
                'text': "I wnat to book an apointment",
                'expected_intent': "appointment_booking",
                'confidence_threshold': 0.7,
                'priority': "medium",
                'description': "Booking request with typos",
                'category': "typos"
            },
            
            # Informal/slang
            {
                'text': "Yo, anyone there?",
                'expected_intent': "agent_availability",
                'confidence_threshold': 0.6,
                'priority': "medium",
                'description': "Informal greeting and availability check",
                'category': "informal"
            },
            {
                'text': "Sup, need to set something up",
                'expected_intent': "appointment_booking",
                'confidence_threshold': 0.6,
                'priority': "medium",
                'description': "Informal booking request",
                'category': "informal"
            },
            
            # Negative sentiment
            {
                'text': "This is ridiculous, I need to speak to someone now!",
                'expected_intent': "complaint",
                'confidence_threshold': 0.8,
                'priority': "high",
                'description': "Angry complaint with urgency",
                'category': "negative"
            },
            
            # Multiple intents in one message
            {
                'text': "Hi there, I have a complaint and I also need to book an appointment",
                'expected_intent': "complaint",  # Primary intent
                'confidence_threshold': 0.6,
                'priority': "high",
                'description': "Multiple intents - complaint and booking",
                'category': "multi_intent"
            }
        ]
        
        return edge_cases
    
    def generate_comprehensive_dataset(self) -> Dict[str, List[Dict]]:
        """
        Generate a comprehensive dataset including standard and edge cases.
        
        Returns:
            Dictionary with different dataset categories
        """
        return {
            'standard_cases': self.generate_test_dataset(samples_per_intent=6),
            'edge_cases': self.generate_edge_cases(),
            'all_examples': self.get_all_examples()
        }
    
    def get_all_examples(self) -> List[Dict[str, Any]]:
        """
        Get all examples from established intents.
        
        Returns:
            List of all examples with metadata
        """
        all_examples = []
        
        for intent_name, intent_data in self.established_intents.items():
            for example in intent_data['examples']:
                all_examples.append({
                    'text': example,
                    'expected_intent': intent_name,
                    'confidence_threshold': intent_data['confidence_threshold'],
                    'priority': intent_data['priority'],
                    'description': intent_data['description']
                })
        
        return all_examples
    
    def save_benchmark_data(self, output_path: str, dataset_type: str = 'comprehensive'):
        """
        Save benchmark data to JSON file.
        
        Args:
            output_path: Path to save the JSON file
            dataset_type: Type of dataset ('standard', 'edge_cases', 'comprehensive')
        """
        if dataset_type == 'comprehensive':
            data = self.generate_comprehensive_dataset()
        elif dataset_type == 'standard':
            data = self.generate_test_dataset()
        elif dataset_type == 'edge_cases':
            data = self.generate_edge_cases()
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
        
        benchmark_data = {
            'metadata': {
                'created_at': datetime.now().isoformat(),
                'dataset_type': dataset_type,
                'total_intents': len(self.established_intents),
                'intent_categories': list(self.established_intents.keys())
            },
            'established_intents': self.established_intents,
            'test_data': data
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(benchmark_data, f, indent=2, ensure_ascii=False)
        
        print(f"📊 Benchmark data saved to: {output_path}")
    
    def get_intent_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the established intents.
        
        Returns:
            Dictionary with intent statistics
        """
        stats = {
            'total_intents': len(self.established_intents),
            'total_examples': sum(len(data['examples']) for data in self.established_intents.values()),
            'priority_distribution': {},
            'confidence_thresholds': {},
            'examples_per_intent': {}
        }
        
        for intent_name, intent_data in self.established_intents.items():
            priority = intent_data['priority']
            threshold = intent_data['confidence_threshold']
            example_count = len(intent_data['examples'])
            
            # Priority distribution
            stats['priority_distribution'][priority] = stats['priority_distribution'].get(priority, 0) + 1
            
            # Confidence thresholds
            stats['confidence_thresholds'][intent_name] = threshold
            
            # Examples per intent
            stats['examples_per_intent'][intent_name] = example_count
        
        return stats

# Example usage and testing
if __name__ == "__main__":
    generator = BenchmarkDataGenerator()
    
    # Print statistics
    stats = generator.get_intent_statistics()
    print("📊 Intent Statistics:")
    print(f"  Total Intents: {stats['total_intents']}")
    print(f"  Total Examples: {stats['total_examples']}")
    print(f"  Priority Distribution: {stats['priority_distribution']}")
    
    # Generate and save comprehensive dataset
    generator.save_benchmark_data(
        'benchmark_dataset.json', 
        dataset_type='comprehensive'
    )
    
    print("\n🚀 Benchmark data generator ready!")
    print("\nAvailable intents:")
    for intent_name, intent_data in ESTABLISHED_INTENTS.items():
        print(f"  - {intent_name}: {len(intent_data['examples'])} examples (priority: {intent_data['priority']})")