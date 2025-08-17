#!/usr/bin/env python3
"""
Production Example: Using the Optimized Intent Classifier

This example demonstrates how to use the integrated 83.8% accuracy model
in a production environment.
"""

import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from server.nlu.optimized_intent_classifier import OptimizedIntentClassifier

def demonstrate_optimized_classifier():
    """Demonstrate the optimized classifier usage"""
    print("🚀 Production Optimized Intent Classifier Demo")
    print("=" * 50)
    
    # Initialize the optimized classifier
    print("📦 Loading optimized classifier...")
    classifier = OptimizedIntentClassifier()
    
    if not classifier.is_loaded:
        print("❌ Failed to load optimized classifier")
        return False
    
    # Get model information
    model_info = classifier.get_model_info()
    print(f"✅ Model loaded successfully!")
    print(f"   📊 Accuracy: {model_info['accuracy']}")
    print(f"   🎯 Classes: {len(model_info['classes'])} intents")
    print(f"   🤖 Model Type: {model_info['model_type']}")
    
    # Production test cases
    test_cases = [
        # Agent availability requests
        "I need to speak to a human agent",
        "Can you transfer me to customer service?",
        "Is there someone available to help me?",
        
        # Technical support
        "I'm having trouble with my account",
        "The system is not working properly",
        "I need technical assistance",
        
        # Information requests
        "What are your business hours?",
        "How can I contact support?",
        "What services do you offer?",
        
        # Greetings and goodbyes
        "Hello, good morning",
        "Hi there, how are you?",
        "Thank you, goodbye",
        "Have a great day!",
        
        # Appointments
        "I'd like to schedule an appointment",
        "Can I book a meeting for tomorrow?",
        
        # Complaints
        "I'm very unhappy with the service",
        "I want to file a complaint",
        
        # Emergencies
        "This is urgent, I need help immediately",
        "Emergency assistance required"
    ]
    
    print(f"\n🧪 Testing {len(test_cases)} production scenarios:")
    print("=" * 50)
    
    results = []
    for i, text in enumerate(test_cases, 1):
        try:
            intent, entities, confidence = classifier.classify_intent_and_extract_entities(text)
            
            print(f"\n{i:2d}. '{text}'")
            print(f"    🎯 Intent: {intent}")
            print(f"    📊 Confidence: {confidence:.3f}")
            if entities:
                print(f"    🔍 Entities: {entities}")
            
            results.append({
                'text': text,
                'intent': intent,
                'confidence': confidence,
                'entities': entities
            })
            
        except Exception as e:
            print(f"    ❌ Error: {e}")
            results.append({
                'text': text,
                'error': str(e)
            })
    
    # Summary statistics
    successful_classifications = [r for r in results if 'intent' in r]
    avg_confidence = sum(r['confidence'] for r in successful_classifications) / len(successful_classifications)
    
    print(f"\n📊 Production Test Summary:")
    print("=" * 50)
    print(f"✅ Successful classifications: {len(successful_classifications)}/{len(test_cases)}")
    print(f"📊 Average confidence: {avg_confidence:.3f}")
    print(f"🎯 Model accuracy: {model_info['accuracy']}")
    
    # Intent distribution
    intent_counts = {}
    for result in successful_classifications:
        intent = result['intent']
        intent_counts[intent] = intent_counts.get(intent, 0) + 1
    
    print(f"\n🎯 Intent Distribution:")
    for intent, count in sorted(intent_counts.items()):
        print(f"   {intent}: {count} samples")
    
    print(f"\n🎉 Production demo completed successfully!")
    return True

def usage_instructions():
    """Print usage instructions for production deployment"""
    print(f"\n📋 Production Usage Instructions:")
    print("=" * 50)
    print("1. Import the OptimizedIntentClassifier:")
    print("   from server.nlu.optimized_intent_classifier import OptimizedIntentClassifier")
    print("")
    print("2. Initialize the classifier:")
    print("   classifier = OptimizedIntentClassifier()")
    print("")
    print("3. Check if model loaded successfully:")
    print("   if classifier.is_loaded:")
    print("       # Ready to use")
    print("")
    print("4. Classify user input:")
    print("   intent, entities, confidence = classifier.classify_intent_and_extract_entities(user_text)")
    print("")
    print("5. Use the results:")
    print("   if confidence > 0.5:  # High confidence threshold")
    print("       # Process the intent")
    print("   else:")
    print("       # Fallback to other classifiers or human agent")
    print("")
    print("📈 Model Performance:")
    print("   • Accuracy: 83.8%")
    print("   • Trained on aligned dataset")
    print("   • Supports 10 intent classes")
    print("   • Fast inference with Random Forest")

if __name__ == "__main__":
    print("🎯 Optimized Intent Classifier - Production Demo\n")
    
    success = demonstrate_optimized_classifier()
    
    if success:
        usage_instructions()
        print("\n✅ Demo completed successfully!")
    else:
        print("\n❌ Demo failed. Please check the model setup.")
        sys.exit(1)