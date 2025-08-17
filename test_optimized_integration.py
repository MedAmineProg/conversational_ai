#!/usr/bin/env python3
"""
Test script for the integrated optimized classifier.
This script tests the 83.8% accuracy model integration.
"""

import sys
import os
import asyncio
import logging

# Add the server directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'server'))

from server.nlu.classifier_config import IntentClassifierManager, ClassifierType
from server.nlu.optimized_intent_classifier import OptimizedIntentClassifier

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_optimized_classifier_direct():
    """Test the OptimizedIntentClassifier directly"""
    print("\n=== Testing OptimizedIntentClassifier Directly ===")
    
    try:
        classifier = OptimizedIntentClassifier()
        
        # Check if model loaded successfully
        model_info = classifier.get_model_info()
        print(f"Model Info: {model_info}")
        
        if not model_info.get('loaded', False):
            print("❌ Model failed to load")
            return False
        
        print(f"✅ Model loaded successfully")
        print(f"   - Model type: {model_info.get('model_type')}")
        print(f"   - Number of classes: {model_info.get('num_classes')}")
        print(f"   - Accuracy: {model_info.get('accuracy')}")
        
        # Test with sample inputs
        test_cases = [
            "I need to speak to an agent",
            "Hello, how are you?",
            "I'm having technical problems",
            "What are your business hours?",
            "Thank you, goodbye",
            "This is an emergency"
        ]
        
        print("\nTesting sample inputs:")
        for text in test_cases:
            intent, entities, confidence = classifier.classify_intent_and_extract_entities(text)
            print(f"   '{text}' -> {intent} (confidence: {confidence:.3f})")
            if entities:
                print(f"      Entities: {entities}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing direct classifier: {e}")
        return False

async def test_classifier_manager():
    """Test the IntentClassifierManager with optimized type"""
    print("\n=== Testing IntentClassifierManager with Optimized Type ===")
    
    try:
        # Create manager with optimized classifier
        manager = IntentClassifierManager(ClassifierType.OPTIMIZED)
        
        # Get classifier info
        info = manager.get_classifier_info()
        print(f"Manager Info: {info}")
        
        if not info.get('optimized_available', False):
            print("❌ Optimized classifier not available in manager")
            return False
        
        print("✅ Optimized classifier available in manager")
        
        # Test classification through manager
        test_cases = [
            "I want to talk to a human agent",
            "Hi there!",
            "I'm experiencing technical issues",
            "Can you tell me your hours?",
            "Thanks, bye!"
        ]
        
        print("\nTesting classification through manager:")
        for text in test_cases:
            intent, entities, confidence = await manager.classify_intent_and_extract_entities(text)
            print(f"   '{text}' -> {intent} (confidence: {confidence:.3f})")
            if entities:
                print(f"      Entities: {entities}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing manager: {e}")
        return False

def test_environment_variable():
    """Test setting the classifier type via environment variable"""
    print("\n=== Testing Environment Variable Configuration ===")
    
    try:
        # Set environment variable
        os.environ['INTENT_CLASSIFIER_TYPE'] = 'optimized'
        
        # Create manager (should pick up env var)
        manager = IntentClassifierManager()
        
        info = manager.get_classifier_info()
        print(f"Manager type from env var: {info.get('type')}")
        
        if info.get('type') == 'optimized':
            print("✅ Environment variable configuration works")
            return True
        else:
            print(f"❌ Expected 'optimized', got '{info.get('type')}'")
            return False
            
    except Exception as e:
        print(f"❌ Error testing environment variable: {e}")
        return False
    finally:
        # Clean up
        if 'INTENT_CLASSIFIER_TYPE' in os.environ:
            del os.environ['INTENT_CLASSIFIER_TYPE']

async def main():
    """Run all tests"""
    print("🧪 Testing Optimized Classifier Integration")
    print("=" * 50)
    
    results = []
    
    # Test 1: Direct classifier
    results.append(test_optimized_classifier_direct())
    
    # Test 2: Manager integration
    results.append(await test_classifier_manager())
    
    # Test 3: Environment variable
    results.append(test_environment_variable())
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    passed = sum(results)
    total = len(results)
    
    print(f"   ✅ Passed: {passed}/{total}")
    print(f"   ❌ Failed: {total - passed}/{total}")
    
    if passed == total:
        print("\n🎉 All tests passed! Optimized classifier integration successful.")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
