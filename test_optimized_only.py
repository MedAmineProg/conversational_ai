#!/usr/bin/env python3
"""
Test Optimized Classifier Integration (without LLM dependencies)
"""

import os
import sys
import asyncio
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Test direct optimized classifier
from server.nlu.optimized_intent_classifier import OptimizedIntentClassifier

def test_optimized_classifier_direct():
    """Test OptimizedIntentClassifier directly"""
    print("🧪 Testing OptimizedIntentClassifier directly...")
    
    classifier = OptimizedIntentClassifier()
    
    if not classifier.is_loaded:
        print("❌ Failed to load optimized classifier")
        return False
        
    # Test classification
    test_cases = [
        "I need to speak to an agent",
        "Hello, how are you?",
        "I'm having technical problems",
        "What are your business hours?",
        "Thank you, goodbye"
    ]
    
    print("\n📝 Testing sample inputs:")
    for text in test_cases:
        try:
            intent, entities, confidence = classifier.classify_intent_and_extract_entities(text)
            print(f"   '{text}'")
            print(f"      -> Intent: {intent}")
            print(f"      -> Confidence: {confidence:.3f}")
            if entities:
                print(f"      -> Entities: {entities}")
            print()
        except Exception as e:
            print(f"   ❌ Error classifying '{text}': {e}")
            return False
            
    print("✅ Direct optimized classifier test passed!")
    return True

def test_environment_variable_config():
    """Test setting classifier type via environment variable"""
    print("\n🧪 Testing environment variable configuration...")
    
    # Set environment variable
    os.environ['INTENT_CLASSIFIER_TYPE'] = 'optimized'
    
    try:
        # Import after setting environment variable
        from server.nlu.classifier_config import ClassifierType
        
        # Check if OPTIMIZED type exists
        if hasattr(ClassifierType, 'OPTIMIZED'):
            print("✅ OPTIMIZED classifier type is available")
            print(f"   ClassifierType.OPTIMIZED = {ClassifierType.OPTIMIZED}")
            return True
        else:
            print("❌ OPTIMIZED classifier type not found")
            return False
            
    except Exception as e:
        print(f"❌ Error testing environment configuration: {e}")
        return False
    finally:
        # Clean up
        if 'INTENT_CLASSIFIER_TYPE' in os.environ:
            del os.environ['INTENT_CLASSIFIER_TYPE']

def main():
    """Run all tests"""
    print("🚀 Starting Optimized Classifier Integration Tests...\n")
    
    tests = [
        ("Direct Optimized Classifier", test_optimized_classifier_direct),
        ("Environment Variable Config", test_environment_variable_config)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"🧪 Running: {test_name}")
        print(f"{'='*50}")
        
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name}: PASSED")
            else:
                print(f"❌ {test_name}: FAILED")
        except Exception as e:
            print(f"❌ {test_name}: ERROR - {e}")
    
    print(f"\n{'='*50}")
    print(f"📊 Test Results Summary:")
    print(f"   ✅ Passed: {passed}/{total}")
    print(f"   ❌ Failed: {total - passed}/{total}")
    
    if passed == total:
        print(f"\n🎉 All tests passed! Optimized classifier integration works correctly.")
        return True
    else:
        print(f"\n⚠️  Some tests failed. Please check the output above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
