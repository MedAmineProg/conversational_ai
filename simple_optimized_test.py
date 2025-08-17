#!/usr/bin/env python3
"""
Simple test script for the optimized classifier without LLM dependencies.
"""

import sys
import os
import logging

# Add the server directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'server'))

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_optimized_classifier_standalone():
    """Test the OptimizedIntentClassifier in standalone mode"""
    print("\n=== Testing OptimizedIntentClassifier Standalone ===")
    
    try:
        # Import only the optimized classifier
        from server.nlu.optimized_intent_classifier import OptimizedIntentClassifier
        
        classifier = OptimizedIntentClassifier()
        
        # Check if model loaded successfully
        model_info = classifier.get_model_info()
        print(f"Model Info: {model_info}")
        
        if not model_info.get('loaded', False):
            print("❌ Model failed to load")
            print(f"   Error: {model_info.get('error', 'Unknown error')}")
            return False
        
        print(f"✅ Model loaded successfully")
        print(f"   - Model type: {model_info.get('model_type')}")
        print(f"   - Vectorizer type: {model_info.get('vectorizer_type')}")
        print(f"   - Number of classes: {model_info.get('num_classes')}")
        print(f"   - Supported classes: {model_info.get('classes', [])}")
        print(f"   - Accuracy: {model_info.get('accuracy')}")
        
        # Test with sample inputs
        test_cases = [
            "I need to speak to an agent",
            "Hello, how are you?",
            "I'm having technical problems",
            "What are your business hours?",
            "Thank you, goodbye",
            "This is an emergency",
            "Can you transfer me to someone?",
            "I need help with my account",
            "What time do you close?",
            "Hi there, good morning"
        ]
        
        print("\nTesting sample inputs:")
        for text in test_cases:
            intent, entities, confidence = classifier.classify_intent_and_extract_entities(text)
            print(f"   '{text}'")
            print(f"      -> Intent: {intent}")
            print(f"      -> Confidence: {confidence:.3f}")
            if entities:
                print(f"      -> Entities: {entities}")
            print()
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing optimized classifier: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_file_exists():
    """Test if the model file exists and is accessible"""
    print("\n=== Testing Model File Accessibility ===")
    
    model_path = os.path.join(
        os.path.dirname(__file__),
        'evaluation_results',
        'final_aligned_model_20250815_162547.pkl'
    )
    
    print(f"Looking for model at: {model_path}")
    
    if os.path.exists(model_path):
        print("✅ Model file exists")
        
        # Check file size
        file_size = os.path.getsize(model_path)
        print(f"   - File size: {file_size:,} bytes ({file_size / (1024*1024):.2f} MB)")
        
        # Try to load with pickle
        try:
            import pickle
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            print("✅ Model file can be loaded with pickle")
            print(f"   - Keys in model data: {list(model_data.keys()) if isinstance(model_data, dict) else 'Not a dict'}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading model file: {e}")
            return False
    else:
        print("❌ Model file does not exist")
        
        # List files in evaluation_results directory
        eval_dir = os.path.join(os.path.dirname(__file__), 'evaluation_results')
        if os.path.exists(eval_dir):
            print(f"\nFiles in {eval_dir}:")
            for file in os.listdir(eval_dir):
                if file.endswith('.pkl'):
                    print(f"   - {file}")
        
        return False

def main():
    """Run all tests"""
    print("🧪 Testing Optimized Classifier (Standalone)")
    print("=" * 50)
    
    results = []
    
    # Test 1: Model file accessibility
    results.append(test_model_file_exists())
    
    # Test 2: Standalone classifier
    results.append(test_optimized_classifier_standalone())
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    passed = sum(results)
    total = len(results)
    
    print(f"   ✅ Passed: {passed}/{total}")
    print(f"   ❌ Failed: {total - passed}/{total}")
    
    if passed == total:
        print("\n🎉 All tests passed! Optimized classifier works correctly.")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
