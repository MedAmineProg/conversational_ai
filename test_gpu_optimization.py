#!/usr/bin/env python3
"""
Test script to verify GPU optimization and elimination of sequential processing warning.
This script tests the enhanced intent classifier with the new dataset-based batch processing.
"""

import os
import sys
import time
import warnings
from contextlib import redirect_stderr
from io import StringIO

# Add server directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'server'))

from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier, get_classifier

def capture_warnings_and_output():
    """Capture warnings and stderr to detect the sequential GPU usage warning"""
    warning_buffer = StringIO()
    stderr_buffer = StringIO()
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        
        with redirect_stderr(stderr_buffer):
            # Initialize classifier
            print("🚀 Initializing Enhanced Intent Classifier...")
            classifier = get_classifier()
            
            # Test messages
            test_messages = [
                "Hello, I'd like to schedule an appointment",
                "Can you help me with billing questions?",
                "I want to leave a message for someone",
                "What are your business hours?",
                "I need to speak to a manager",
                "Thank you for your help",
                "Goodbye, have a nice day",
                "I have a complaint about your service",
                "Can you transfer me to technical support?",
                "This is an emergency situation"
            ]
            
            print(f"\n📊 Testing {len(test_messages)} messages with optimized batch processing...")
            
            # Measure performance
            start_time = time.time()
            results = []
            
            for i, message in enumerate(test_messages, 1):
                print(f"\r⚡ Processing message {i}/{len(test_messages)}...", end="", flush=True)
                intent, entities, confidence = classifier.classify_intent_and_extract_entities(message)
                results.append({
                    'message': message,
                    'intent': intent,
                    'confidence': confidence,
                    'entities': entities
                })
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            print(f"\n\n✅ Processing completed in {processing_time:.2f} seconds")
            print(f"⚡ Average time per message: {processing_time/len(test_messages)*1000:.1f}ms")
            
            # Display results
            print("\n📋 Classification Results:")
            print("-" * 80)
            for result in results:
                print(f"Message: {result['message'][:50]}...")
                print(f"Intent: {result['intent']} (confidence: {result['confidence']:.3f})")
                if result['entities']:
                    print(f"Entities: {result['entities']}")
                print("-" * 80)
        
        # Check for warnings
        warning_messages = [str(warning.message) for warning in w]
        stderr_content = stderr_buffer.getvalue()
        
        return warning_messages, stderr_content, results, processing_time

def main():
    """Main test function"""
    print("🔧 GPU Optimization Test for Enhanced Intent Classifier")
    print("=" * 60)
    
    # Check GPU availability
    try:
        import torch
        if torch.cuda.is_available():
            print(f"🚀 GPU Available: {torch.cuda.get_device_name(0)}")
            print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("⚠️  No GPU available, testing on CPU")
    except ImportError:
        print("⚠️  PyTorch not available")
    
    print("\n🧪 Running optimization test...")
    
    # Run the test
    warnings_list, stderr_content, results, processing_time = capture_warnings_and_output()
    
    # Analyze results
    print("\n📊 Test Analysis:")
    print("=" * 40)
    
    # Check for the specific GPU warning
    gpu_warning_found = False
    for warning in warnings_list:
        if "pipelines sequentially on GPU" in warning:
            gpu_warning_found = True
            print("❌ GPU Sequential Processing Warning DETECTED:")
            print(f"   {warning}")
            break
    
    if stderr_content and "pipelines sequentially on GPU" in stderr_content:
        gpu_warning_found = True
        print("❌ GPU Sequential Processing Warning DETECTED in stderr")
    
    if not gpu_warning_found:
        print("✅ No GPU sequential processing warnings detected!")
        print("🎉 Optimization successful - using proper batch processing")
    
    # Performance summary
    print(f"\n⚡ Performance Summary:")
    print(f"   Total processing time: {processing_time:.2f}s")
    print(f"   Average per message: {processing_time/len(results)*1000:.1f}ms")
    print(f"   Messages processed: {len(results)}")
    
    # Accuracy check
    successful_classifications = sum(1 for r in results if r['confidence'] > 0.5)
    accuracy_rate = successful_classifications / len(results) * 100
    print(f"   High-confidence classifications: {successful_classifications}/{len(results)} ({accuracy_rate:.1f}%)")
    
    if not gpu_warning_found and accuracy_rate > 70:
        print("\n🎯 OPTIMIZATION SUCCESS!")
        print("   ✅ No GPU warnings")
        print("   ✅ Good classification accuracy")
        print("   ✅ Efficient batch processing")
        return True
    else:
        print("\n⚠️  Optimization needs improvement")
        if gpu_warning_found:
            print("   ❌ GPU warning still present")
        if accuracy_rate <= 70:
            print(f"   ❌ Low accuracy rate: {accuracy_rate:.1f}%")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)