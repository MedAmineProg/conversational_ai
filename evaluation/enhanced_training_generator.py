import os
import sys
import json
import random
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
import itertools

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.benchmark_intents import ESTABLISHED_INTENTS

@dataclass
class TrainingExample:
    text: str
    intent: str
    entities: List[Dict[str, Any]]
    confidence: float = 1.0
    source: str = "generated"

class EnhancedTrainingGenerator:
    """
    Advanced training data generator that creates diverse, high-quality
    training examples using multiple augmentation techniques.
    """
    
    def __init__(self):
        self.base_intents = ESTABLISHED_INTENTS
        
        # Augmentation templates for each intent type
        self.augmentation_templates = {
            "greeting": [
                "Good {time_of_day}, {greeting_word}",
                "{greeting_word} there, {polite_phrase}",
                "{greeting_word}, {question_phrase}",
                "Hi, this is {name}, {greeting_phrase}",
                "{formal_greeting}, {purpose_phrase}"
            ],
            "goodbye": [
                "{goodbye_word}, {thanks_phrase}",
                "Thanks for {service_phrase}, {goodbye_word}",
                "{goodbye_word} and {well_wishes}",
                "I'll {action_phrase}, {goodbye_word}",
                "{polite_goodbye}, {future_phrase}"
            ],
            "agent_availability": [
                "I need to {action} with {agent_type}",
                "Can you {connect_action} me to {agent_type}?",
                "Is {agent_type} {availability_status}?",
                "I'd like to {speak_action} {agent_type}",
                "{urgency_phrase}, I need {agent_type}"
            ],
            "appointment_booking": [
                "I want to {book_action} {appointment_type}",
                "Can I {schedule_action} {appointment_type} for {time_phrase}?",
                "I need {appointment_type} {time_preference}",
                "Is {time_phrase} {availability_phrase} for {appointment_type}?",
                "{urgency_phrase} {appointment_type} {time_phrase}"
            ],
            "message_taking": [
                "Can you {message_action} that {message_content}?",
                "Please {tell_action} {recipient} {message_content}",
                "I want to {leave_action} {message_type}",
                "{message_action} {recipient} {message_content}",
                "Can {recipient} {callback_action}?"
            ],
            "information_request": [
                "What are your {info_type}?",
                "Can you tell me about {info_topic}?",
                "I need information about {info_subject}",
                "How {question_word} {info_query}?",
                "Where can I find {info_item}?"
            ],
            "complaint": [
                "I'm {complaint_emotion} about {complaint_subject}",
                "I have a {complaint_type} with {service_aspect}",
                "This is {complaint_severity} - {complaint_details}",
                "I want to {complaint_action} about {complaint_issue}",
                "{complaint_subject} is {complaint_adjective}"
            ],
            "transfer_request": [
                "Transfer me to {department}",
                "I need to speak with {department_role}",
                "Can you {route_action} me to {department}?",
                "Connect me with {specialist_type}",
                "I need {department} {urgency_phrase}"
            ],
            "technical_support": [
                "I'm having {tech_issue} with {tech_product}",
                "{tech_product} is {tech_problem}",
                "Can you help me {tech_action} {tech_item}?",
                "I need {tech_assistance} with {tech_subject}",
                "{tech_problem_phrase} {tech_product}"
            ],
            "emergency": [
                "This is {emergency_type}!",
                "I need {emergency_action} {urgency_phrase}!",
                "{emergency_situation} - {emergency_request}!",
                "Emergency: {emergency_details}",
                "{urgency_phrase} - {emergency_problem}!"
            ]
        }
        
        # Vocabulary for template filling
        self.vocabulary = {
            "time_of_day": ["morning", "afternoon", "evening"],
            "greeting_word": ["hello", "hi", "hey", "greetings"],
            "polite_phrase": ["how are you", "hope you're well", "nice to meet you"],
            "question_phrase": ["how can I help you", "what can I do for you", "how may I assist"],
            "name": ["John", "Sarah", "Mike", "Lisa", "David", "Emma"],
            "greeting_phrase": ["how are you doing", "hope you're having a good day"],
            "formal_greeting": ["Good day", "Greetings", "Hello there"],
            "purpose_phrase": ["I'm calling about", "I need help with", "I have a question"],
            
            "goodbye_word": ["goodbye", "bye", "farewell", "see you", "take care"],
            "thanks_phrase": ["thank you", "thanks so much", "I appreciate it"],
            "service_phrase": ["your help", "the assistance", "everything"],
            "well_wishes": ["have a great day", "take care", "all the best"],
            "action_phrase": ["call back later", "try again", "follow up"],
            "polite_goodbye": ["Thank you again", "I appreciate your time"],
            "future_phrase": ["talk to you soon", "speak with you later"],
            
            "action": ["speak", "talk", "chat", "discuss"],
            "agent_type": ["an agent", "a representative", "someone", "a person", "customer service"],
            "connect_action": ["connect", "transfer", "route", "put through"],
            "availability_status": ["available", "free", "there", "working"],
            "speak_action": ["speak with", "talk to", "chat with"],
            "urgency_phrase": ["urgently", "as soon as possible", "right away", "immediately"],
            
            "book_action": ["book", "schedule", "arrange", "set up"],
            "appointment_type": ["an appointment", "a meeting", "a consultation", "a session"],
            "schedule_action": ["schedule", "book", "arrange", "set up"],
            "time_phrase": ["tomorrow", "next week", "this afternoon", "Monday"],
            "time_preference": ["soon", "this week", "next month"],
            "availability_phrase": ["available", "open", "free"],
            
            "message_action": ["tell", "let know", "inform", "pass along"],
            "message_content": ["I called", "I'll call back", "it's urgent"],
            "tell_action": ["tell", "inform", "let know"],
            "recipient": ["them", "him", "her", "the manager"],
            "leave_action": ["leave", "record", "take down"],
            "message_type": ["a message", "a voicemail", "a note"],
            "callback_action": ["call me back", "return my call", "get back to me"],
            
            "info_type": ["hours", "prices", "services", "policies"],
            "info_topic": ["your services", "pricing", "availability"],
            "info_subject": ["your company", "this product", "your services"],
            "question_word": ["much does", "long does", "often do"],
            "info_query": ["this cost", "this work", "you operate"],
            "info_item": ["information", "details", "more about this"],
            
            "complaint_emotion": ["upset", "frustrated", "disappointed", "angry"],
            "complaint_subject": ["your service", "this product", "the wait time"],
            "complaint_type": ["problem", "issue", "complaint", "concern"],
            "service_aspect": ["the service", "your product", "the quality"],
            "complaint_severity": ["unacceptable", "terrible", "awful", "disappointing"],
            "complaint_details": ["I'm very upset", "this needs to be fixed", "I want a refund"],
            "complaint_action": ["complain", "file a complaint", "speak to a manager"],
            "complaint_issue": ["poor service", "defective product", "long wait times"],
            "complaint_adjective": ["terrible", "unacceptable", "disappointing", "awful"],
            
            "department": ["billing", "sales", "support", "technical", "customer service"],
            "department_role": ["a manager", "a supervisor", "billing", "technical support"],
            "route_action": ["route", "transfer", "connect", "direct"],
            "specialist_type": ["a specialist", "technical support", "a manager"],
            
            "tech_issue": ["problems", "trouble", "issues", "difficulties"],
            "tech_product": ["my computer", "the software", "my phone", "the app"],
            "tech_problem": ["not working", "broken", "malfunctioning", "acting up"],
            "tech_action": ["fix", "troubleshoot", "repair", "set up"],
            "tech_item": ["this device", "my computer", "the software"],
            "tech_assistance": ["help", "support", "assistance", "guidance"],
            "tech_subject": ["my computer", "this software", "my account"],
            "tech_problem_phrase": ["I can't get", "There's something wrong with", "I'm having trouble with"],
            
            "emergency_type": ["an emergency", "urgent", "critical"],
            "emergency_action": ["help", "assistance", "support"],
            "emergency_situation": ["Emergency", "Urgent situation", "Critical issue"],
            "emergency_request": ["need help now", "this can't wait", "immediate assistance"],
            "emergency_details": ["system is down", "urgent problem", "critical issue"],
            "emergency_problem": ["major problem", "system failure", "critical error"]
        }
        
        # Noise and variation patterns
        self.noise_patterns = [
            lambda text: text + ", please",
            lambda text: "Um, " + text,
            lambda text: text + ", if possible",
            lambda text: "Excuse me, " + text,
            lambda text: text + ", thank you",
            lambda text: "Hi there, " + text,
            lambda text: text + ", I hope",
            lambda text: "Sorry to bother you, " + text,
            lambda text: text + ", could you help?",
            lambda text: "Hello, " + text + ", please"
        ]
        
        # Typo simulation patterns
        self.typo_patterns = {
            "the": ["teh", "hte"],
            "you": ["u", "yu"],
            "please": ["plz", "pls"],
            "thank": ["thx", "thanx"],
            "with": ["w/", "wit"],
            "your": ["ur", "you're"],
            "appointment": ["appt", "appointmnt"],
            "information": ["info", "informaton"]
        }
    
    def generate_from_templates(self, intent: str, count: int = 50) -> List[TrainingExample]:
        """Generate training examples using templates and vocabulary."""
        examples = []
        
        if intent not in self.augmentation_templates:
            return examples
        
        templates = self.augmentation_templates[intent]
        
        for _ in range(count):
            template = random.choice(templates)
            
            # Fill template with vocabulary
            filled_text = template
            for placeholder in self.vocabulary:
                if f"{{{placeholder}}}" in filled_text:
                    replacement = random.choice(self.vocabulary[placeholder])
                    filled_text = filled_text.replace(f"{{{placeholder}}}", replacement)
            
            # Add noise occasionally
            if random.random() < 0.3:
                noise_func = random.choice(self.noise_patterns)
                filled_text = noise_func(filled_text)
            
            # Add typos occasionally
            if random.random() < 0.1:
                filled_text = self._add_typos(filled_text)
            
            examples.append(TrainingExample(
                text=filled_text,
                intent=intent,
                entities=[],
                confidence=0.9,
                source="template"
            ))
        
        return examples
    
    def generate_variations(self, base_examples: List[str], intent: str) -> List[TrainingExample]:
        """Generate variations of existing examples."""
        examples = []
        
        for base_text in base_examples:
            # Original example
            examples.append(TrainingExample(
                text=base_text,
                intent=intent,
                entities=[],
                confidence=1.0,
                source="original"
            ))
            
            # Generate variations
            variations = [
                self._add_politeness(base_text),
                self._add_urgency(base_text),
                self._add_context(base_text),
                self._simplify_text(base_text),
                self._add_noise(base_text)
            ]
            
            for variation in variations:
                if variation and variation != base_text:
                    examples.append(TrainingExample(
                        text=variation,
                        intent=intent,
                        entities=[],
                        confidence=0.8,
                        source="variation"
                    ))
        
        return examples
    
    def generate_comprehensive_dataset(self, examples_per_intent: int = 100) -> List[TrainingExample]:
        """Generate a comprehensive training dataset."""
        all_examples = []
        
        print(f"🔄 Generating comprehensive training dataset...")
        print(f"📊 Target: {examples_per_intent} examples per intent")
        
        for intent, base_examples in self.base_intents.items():
            print(f"   🎯 Generating for {intent}...")
            
            # Generate from base examples
            base_training = self.generate_variations(base_examples, intent)
            
            # Generate from templates
            template_training = self.generate_from_templates(intent, examples_per_intent // 2)
            
            # Combine and limit
            intent_examples = base_training + template_training
            
            # Shuffle and limit to target count
            random.shuffle(intent_examples)
            intent_examples = intent_examples[:examples_per_intent]
            
            all_examples.extend(intent_examples)
            print(f"   ✅ Generated {len(intent_examples)} examples for {intent}")
        
        # Shuffle final dataset
        random.shuffle(all_examples)
        
        print(f"✅ Total training examples generated: {len(all_examples)}")
        return all_examples
    
    def _add_politeness(self, text: str) -> str:
        """Add polite phrases to text."""
        polite_starters = ["Please", "Could you", "Would you mind", "If possible"]
        polite_enders = ["please", "thank you", "if you don't mind", "I'd appreciate it"]
        
        if random.random() < 0.5:
            starter = random.choice(polite_starters)
            text = f"{starter}, {text.lower()}"
        
        if random.random() < 0.5:
            ender = random.choice(polite_enders)
            text = f"{text}, {ender}"
        
        return text
    
    def _add_urgency(self, text: str) -> str:
        """Add urgency indicators to text."""
        urgency_phrases = ["urgently", "as soon as possible", "right away", "immediately", "ASAP"]
        
        if random.random() < 0.3:
            urgency = random.choice(urgency_phrases)
            text = f"{text} {urgency}"
        
        return text
    
    def _add_context(self, text: str) -> str:
        """Add contextual information to text."""
        context_starters = [
            "Hi, I'm calling because",
            "Hello, I need help with",
            "Good morning, I have a question about",
            "Excuse me, I was wondering if"
        ]
        
        if random.random() < 0.4:
            context = random.choice(context_starters)
            text = f"{context} {text.lower()}"
        
        return text
    
    def _simplify_text(self, text: str) -> str:
        """Create simplified version of text."""
        # Remove common words
        words = text.split()
        simplified_words = []
        
        skip_words = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "being"}
        
        for word in words:
            if word.lower() not in skip_words or len(simplified_words) < 2:
                simplified_words.append(word)
        
        return " ".join(simplified_words)
    
    def _add_noise(self, text: str) -> str:
        """Add realistic noise to text."""
        noise_func = random.choice(self.noise_patterns)
        return noise_func(text)
    
    def _add_typos(self, text: str) -> str:
        """Add realistic typos to text."""
        words = text.split()
        
        for i, word in enumerate(words):
            clean_word = word.lower().strip('.,!?')
            if clean_word in self.typo_patterns and random.random() < 0.3:
                typo = random.choice(self.typo_patterns[clean_word])
                words[i] = word.replace(clean_word, typo)
        
        return " ".join(words)
    
    def save_training_data(self, examples: List[TrainingExample], filename: str = "enhanced_training_data.json"):
        """Save training data to JSON file."""
        data = {
            "metadata": {
                "total_examples": len(examples),
                "intents": list(set(ex.intent for ex in examples)),
                "sources": list(set(ex.source for ex in examples)),
                "generation_method": "enhanced_template_based"
            },
            "examples": [
                {
                    "text": ex.text,
                    "intent": ex.intent,
                    "entities": ex.entities,
                    "confidence": ex.confidence,
                    "source": ex.source
                }
                for ex in examples
            ]
        }
        
        os.makedirs("evaluation_results", exist_ok=True)
        filepath = os.path.join("evaluation_results", filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Training data saved to: {filepath}")
        return filepath
    
    def get_statistics(self, examples: List[TrainingExample]) -> Dict[str, Any]:
        """Get statistics about the training dataset."""
        intent_counts = {}
        source_counts = {}
        
        for ex in examples:
            intent_counts[ex.intent] = intent_counts.get(ex.intent, 0) + 1
            source_counts[ex.source] = source_counts.get(ex.source, 0) + 1
        
        return {
            "total_examples": len(examples),
            "unique_intents": len(intent_counts),
            "intent_distribution": intent_counts,
            "source_distribution": source_counts,
            "average_confidence": sum(ex.confidence for ex in examples) / len(examples),
            "text_lengths": {
                "min": min(len(ex.text.split()) for ex in examples),
                "max": max(len(ex.text.split()) for ex in examples),
                "avg": sum(len(ex.text.split()) for ex in examples) / len(examples)
            }
        }

# Test the enhanced training generator
if __name__ == "__main__":
    print("🧪 Testing Enhanced Training Generator")
    print("=" * 50)
    
    generator = EnhancedTrainingGenerator()
    
    # Generate comprehensive dataset
    training_examples = generator.generate_comprehensive_dataset(examples_per_intent=50)
    
    # Get statistics
    stats = generator.get_statistics(training_examples)
    
    print("\n📊 TRAINING DATA STATISTICS")
    print("=" * 30)
    print(f"Total examples: {stats['total_examples']}")
    print(f"Unique intents: {stats['unique_intents']}")
    print(f"Average confidence: {stats['average_confidence']:.2f}")
    print(f"Text length - Min: {stats['text_lengths']['min']}, Max: {stats['text_lengths']['max']}, Avg: {stats['text_lengths']['avg']:.1f}")
    
    print("\n📈 Intent Distribution:")
    for intent, count in stats['intent_distribution'].items():
        print(f"  {intent}: {count}")
    
    print("\n📝 Source Distribution:")
    for source, count in stats['source_distribution'].items():
        print(f"  {source}: {count}")
    
    # Show sample examples
    print("\n🔍 SAMPLE EXAMPLES")
    print("=" * 20)
    for intent in list(stats['intent_distribution'].keys())[:3]:
        intent_examples = [ex for ex in training_examples if ex.intent == intent][:3]
        print(f"\n{intent.upper()}:")
        for i, ex in enumerate(intent_examples, 1):
            print(f"  {i}. {ex.text} [{ex.source}]")
    
    # Save training data
    filepath = generator.save_training_data(training_examples)
    
    print(f"\n✅ Enhanced training data generation complete!")
    print(f"📁 Saved to: {filepath}")