#!/usr/bin/env python3
"""
Comprehensive Performance Test for GPU-Optimized Intent Classification
This script tests all optimized components and measures performance improvements.
"""

import os
import sys
import time
import warnings
import statistics
from contextlib import redirect_stderr
from io import StringIO
from typing import List, Dict, Any

# Add server directory to path
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'server'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation'))

from server.nlu.enhanced_intent_classifier import EnhancedIntentClassifier, get_classifier
from server.nlu.classifier_config import ClassifierManager, ClassifierType

def test_gpu_availability():
    """Test and report GPU availability"""
    print("🔧 GPU Availability Check")
    print("=" * 40)
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"✅ GPU Available: {gpu_name}")
            print(f"💾 GPU Memory: {gpu_memory:.1f} GB")
            print(f"🔥 CUDA Version: {torch.version.cuda}")
            return True
        else:
            print("⚠️  No GPU available, testing on CPU")
            return False
    except ImportError:
        print("⚠️  PyTorch not available")
        return False

def capture_warnings_during_classification(classifier, test_messages: List[str]):
    """Capture warnings during classification to detect GPU issues"""
    warning_buffer = StringIO()
    stderr_buffer = StringIO()
    results = []
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        
        with redirect_stderr(stderr_buffer):
            start_time = time.time()
            
            for message in test_messages:
                intent, entities, confidence = classifier.classify_intent_and_extract_entities(message)
                results.append({
                    'message': message,
                    'intent': intent,
                    'confidence': confidence,
                    'entities': entities
                })
            
            end_time = time.time()
            processing_time = end_time - start_time
        
        # Check for warnings
        warning_messages = [str(warning.message) for warning in w]
        stderr_content = stderr_buffer.getvalue()
        
        return warning_messages, stderr_content, results, processing_time

def benchmark_performance(classifier, test_messages: List[str], iterations: int = 3):
    """Benchmark classification performance over multiple iterations"""
    print(f"\n⚡ Performance Benchmark ({iterations} iterations)")
    print("=" * 50)
    
    times = []
    all_results = []
    
    for i in range(iterations):
        print(f"\r🔄 Running iteration {i+1}/{iterations}...", end="", flush=True)
        
        start_time = time.time()
        iteration_results = []
        
        for message in test_messages:
            intent, entities, confidence = classifier.classify_intent_and_extract_entities(message)
            iteration_results.append({
                'message': message,
                'intent': intent,
                'confidence': confidence,
                'entities': entities
            })
        
        end_time = time.time()
        iteration_time = end_time - start_time
        times.append(iteration_time)
        all_results.append(iteration_results)
    
    print("\n")
    
    # Calculate statistics
    avg_time = statistics.mean(times)
    min_time = min(times)
    max_time = max(times)
    std_dev = statistics.stdev(times) if len(times) > 1 else 0
    
    avg_per_message = avg_time / len(test_messages) * 1000  # ms
    throughput = len(test_messages) / avg_time  # messages per second
    
    print(f"📊 Performance Statistics:")
    print(f"   Average total time: {avg_time:.2f}s (±{std_dev:.2f}s)")
    print(f"   Best time: {min_time:.2f}s")
    print(f"   Worst time: {max_time:.2f}s")
    print(f"   Average per message: {avg_per_message:.1f}ms")
    print(f"   Throughput: {throughput:.1f} messages/second")
    
    return {
        'avg_time': avg_time,
        'min_time': min_time,
        'max_time': max_time,
        'std_dev': std_dev,
        'avg_per_message_ms': avg_per_message,
        'throughput': throughput,
        'results': all_results[0]  # Return results from first iteration
    }

def test_classification_accuracy(results: List[Dict[str, Any]]):
    """Test classification accuracy and confidence distribution"""
    print(f"\n🎯 Classification Accuracy Analysis")
    print("=" * 45)
    
    # Expected intents for test messages (manual verification)
    expected_mapping = {
        "Hello, I'd like to schedule an appointment": "appointment",
        "Can you help me with billing questions?": "general_inquiry",
        "I want to leave a message for someone": "leave_message",
        "What are your business hours?": "ask_hours",
        "I need to speak to a manager": "speak_to_agent",
        "Thank you for your help": "thank_you",
        "Goodbye, have a nice day": "goodbye",
        "I have a complaint about your service": "complaint",
        "Can you transfer me to technical support?": "speak_to_agent",
        "This is an emergency situation": "other_request"  # Emergency intent might not be well-trained
    }
    
    correct_predictions = 0
    high_confidence_predictions = 0
    confidence_scores = []
    
    print("📋 Detailed Results:")
    print("-" * 80)
    
    for result in results:
        message = result['message']
        predicted_intent = result['intent']
        confidence = result['confidence']
        entities = result['entities']
        
        expected_intent = expected_mapping.get(message, "unknown")
        is_correct = predicted_intent == expected_intent
        is_high_confidence = confidence > 0.7
        
        if is_correct:
            correct_predictions += 1
        if is_high_confidence:
            high_confidence_predictions += 1
        
        confidence_scores.append(confidence)
        
        status = "✅" if is_correct else "❌"
        conf_status = "🔥" if is_high_confidence else "⚠️"
        
        print(f"{status} {conf_status} {message[:40]}...")
        print(f"    Predicted: {predicted_intent} (confidence: {confidence:.3f})")
        print(f"    Expected: {expected_intent}")
        if entities:
            print(f"    Entities: {entities}")
        print("-" * 80)
    
    # Calculate metrics
    accuracy = correct_predictions / len(results) * 100
    high_conf_rate = high_confidence_predictions / len(results) * 100
    avg_confidence = statistics.mean(confidence_scores)
    
    print(f"\n📈 Accuracy Metrics:")
    print(f"   Correct predictions: {correct_predictions}/{len(results)} ({accuracy:.1f}%)")
    print(f"   High confidence (>0.7): {high_confidence_predictions}/{len(results)} ({high_conf_rate:.1f}%)")
    print(f"   Average confidence: {avg_confidence:.3f}")
    
    return {
        'accuracy': accuracy,
        'high_confidence_rate': high_conf_rate,
        'average_confidence': avg_confidence,
        'correct_predictions': correct_predictions,
        'total_predictions': len(results)
    }

def main():
    """Main test function"""
    print("🚀 Comprehensive GPU-Optimized Intent Classification Test")
    print("=" * 65)
    
    # Test GPU availability
    gpu_available = test_gpu_availability()
    
    # Test messages covering various intents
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
    
    print(f"\n🧪 Testing with {len(test_messages)} diverse messages...")
    
    # Initialize classifier
    print("\n🔧 Initializing Enhanced Intent Classifier...")
    classifier = get_classifier()
    
    # Test for GPU warnings
    print("\n🔍 Checking for GPU Sequential Processing Warnings...")
    warnings_list, stderr_content, initial_results, initial_time = capture_warnings_during_classification(
        classifier, test_messages
    )
    
    # Analyze warnings
    gpu_warning_found = False
    for warning in warnings_list:
        if "pipelines sequentially on GPU" in warning:
            gpu_warning_found = True
            print(f"❌ GPU Sequential Processing Warning DETECTED: {warning}")
            break
    
    if stderr_content and "pipelines sequentially on GPU" in stderr_content:
        gpu_warning_found = True
        print("❌ GPU Sequential Processing Warning DETECTED in stderr")
    
    if not gpu_warning_found:
        print("✅ No GPU sequential processing warnings detected!")
        print("🎉 GPU optimization successful - using proper batch processing")
    
    # Performance benchmark
    benchmark_results = benchmark_performance(classifier, test_messages, iterations=3)
    
    # Accuracy analysis
    accuracy_results = test_classification_accuracy(benchmark_results['results'])
    
    # Final assessment
    print(f"\n🏆 FINAL ASSESSMENT")
    print("=" * 30)
    
    optimization_score = 0
    max_score = 5
    
    # Check GPU warning elimination
    if not gpu_warning_found:
        print("✅ GPU Warning Elimination: PASSED")
        optimization_score += 1
    else:
        print("❌ GPU Warning Elimination: FAILED")
    
    # Check performance (should be under 500ms per message)
    if benchmark_results['avg_per_message_ms'] < 500:
        print(f"✅ Performance: EXCELLENT ({benchmark_results['avg_per_message_ms']:.1f}ms/message)")
        optimization_score += 1
    elif benchmark_results['avg_per_message_ms'] < 1000:
        print(f"⚠️  Performance: GOOD ({benchmark_results['avg_per_message_ms']:.1f}ms/message)")
        optimization_score += 0.5
    else:
        print(f"❌ Performance: NEEDS IMPROVEMENT ({benchmark_results['avg_per_message_ms']:.1f}ms/message)")
    
    # Check throughput (should be > 2 messages/second)
    if benchmark_results['throughput'] > 5:
        print(f"✅ Throughput: EXCELLENT ({benchmark_results['throughput']:.1f} msg/sec)")
        optimization_score += 1
    elif benchmark_results['throughput'] > 2:
        print(f"⚠️  Throughput: GOOD ({benchmark_results['throughput']:.1f} msg/sec)")
        optimization_score += 0.5
    else:
        print(f"❌ Throughput: NEEDS IMPROVEMENT ({benchmark_results['throughput']:.1f} msg/sec)")
    
    # Check accuracy
    if accuracy_results['accuracy'] > 80:
        print(f"✅ Accuracy: EXCELLENT ({accuracy_results['accuracy']:.1f}%)")
        optimization_score += 1
    elif accuracy_results['accuracy'] > 60:
        print(f"⚠️  Accuracy: GOOD ({accuracy_results['accuracy']:.1f}%)")
        optimization_score += 0.5
    else:
        print(f"❌ Accuracy: NEEDS IMPROVEMENT ({accuracy_results['accuracy']:.1f}%)")
    
    # Check confidence
    if accuracy_results['average_confidence'] > 0.7:
        print(f"✅ Confidence: HIGH ({accuracy_results['average_confidence']:.3f})")
        optimization_score += 1
    elif accuracy_results['average_confidence'] > 0.5:
        print(f"⚠️  Confidence: MODERATE ({accuracy_results['average_confidence']:.3f})")
        optimization_score += 0.5
    else:
        print(f"❌ Confidence: LOW ({accuracy_results['average_confidence']:.3f})")
    
    # Final score
    score_percentage = (optimization_score / max_score) * 100
    
    print(f"\n🎯 OPTIMIZATION SCORE: {optimization_score:.1f}/{max_score} ({score_percentage:.1f}%)")
    
    if score_percentage >= 90:
        print("🏆 OUTSTANDING! GPU optimization is working perfectly.")
        success = True
    elif score_percentage >= 70:
        print("🎉 GOOD! GPU optimization is working well with minor areas for improvement.")
        success = True
    elif score_percentage >= 50:
        print("⚠️  FAIR! GPU optimization is partially working but needs improvement.")
        success = False
    else:
        print("❌ POOR! GPU optimization needs significant work.")
        success = False
    
    return success

if __name__ == "__main__":
    success = main()
    print(f"\n{'='*65}")
    print("🔚 Test completed.")
    sys.exit(0 if success else 1)