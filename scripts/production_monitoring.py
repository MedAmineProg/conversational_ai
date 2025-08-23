#!/usr/bin/env python3
"""
Production NLU Monitoring System

Real-time monitoring and alerting for the production intent classification system.
Tracks performance metrics, system health, and provides automated alerts.
"""

import os
import sys
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
import threading
import psutil

# Add paths for imports
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'server'))

from nlu.production_intent_classifier import ProductionIntentClassifier

@dataclass
class PerformanceMetrics:
    """Performance metrics for monitoring"""
    timestamp: str
    processing_time_ms: float
    confidence: float
    intent: str
    uncertainty: float
    models_used: int
    memory_usage_mb: float
    cpu_usage_percent: float

@dataclass
class SystemHealth:
    """System health indicators"""
    timestamp: str
    avg_processing_time: float
    avg_confidence: float
    success_rate: float
    memory_usage_mb: float
    cpu_usage_percent: float
    disk_usage_percent: float
    active_connections: int
    error_count: int
    alert_level: str  # 'green', 'yellow', 'red'

class ProductionMonitor:
    """Production monitoring system for NLU classifier"""
    
    def __init__(self, alert_thresholds: Dict[str, float] = None):
        self.classifier = ProductionIntentClassifier()
        self.metrics_history = deque(maxlen=1000)  # Keep last 1000 metrics
        self.health_history = deque(maxlen=100)    # Keep last 100 health checks
        self.error_log = deque(maxlen=500)         # Keep last 500 errors
        
        # Default alert thresholds
        self.thresholds = alert_thresholds or {
            'max_processing_time_ms': 100.0,
            'min_confidence': 0.3,
            'max_memory_usage_mb': 2048.0,
            'max_cpu_usage_percent': 80.0,
            'max_error_rate': 0.05,
            'min_success_rate': 0.95
        }
        
        # Monitoring state
        self.monitoring_active = False
        self.monitor_thread = None
        self.last_health_check = None
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('production_monitoring.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        print("🔍 Production NLU Monitor initialized")
        print(f"📊 Alert thresholds: {self.thresholds}")
    
    def classify_with_monitoring(self, text: str) -> Dict[str, Any]:
        """Classify intent with performance monitoring"""
        start_time = time.time()
        
        try:
            # Get system metrics before classification
            memory_before = psutil.virtual_memory().used / 1024 / 1024
            cpu_before = psutil.cpu_percent()
            
            # Perform classification
            result = self.classifier.classify_intent(text)
            
            # Calculate metrics
            processing_time = (time.time() - start_time) * 1000
            memory_after = psutil.virtual_memory().used / 1024 / 1024
            cpu_after = psutil.cpu_percent()
            
            # Create performance metric
            metric = PerformanceMetrics(
                timestamp=datetime.now().isoformat(),
                processing_time_ms=processing_time,
                confidence=result.get('confidence', 0.0),
                intent=result.get('intent', 'unknown'),
                uncertainty=result.get('uncertainty', 0.0),
                models_used=result.get('models_used', 0),
                memory_usage_mb=memory_after,
                cpu_usage_percent=cpu_after
            )
            
            # Store metric
            self.metrics_history.append(metric)
            
            # Check for alerts
            self._check_performance_alerts(metric)
            
            # Add monitoring info to result
            result['monitoring'] = {
                'processing_time_ms': processing_time,
                'memory_usage_mb': memory_after,
                'cpu_usage_percent': cpu_after,
                'metric_id': len(self.metrics_history)
            }
            
            return result
            
        except Exception as e:
            # Log error
            error_info = {
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'text': text[:100] + '...' if len(text) > 100 else text
            }
            self.error_log.append(error_info)
            self.logger.error(f"Classification error: {e}")
            
            # Return error result
            return {
                'intent': 'error',
                'confidence': 0.0,
                'uncertainty': 1.0,
                'error': str(e),
                'monitoring': {
                    'processing_time_ms': (time.time() - start_time) * 1000,
                    'error': True
                }
            }
    
    def _check_performance_alerts(self, metric: PerformanceMetrics):
        """Check if performance metric triggers any alerts"""
        alerts = []
        
        if metric.processing_time_ms > self.thresholds['max_processing_time_ms']:
            alerts.append(f"High processing time: {metric.processing_time_ms:.2f}ms")
        
        if metric.confidence < self.thresholds['min_confidence']:
            alerts.append(f"Low confidence: {metric.confidence:.3f}")
        
        if metric.memory_usage_mb > self.thresholds['max_memory_usage_mb']:
            alerts.append(f"High memory usage: {metric.memory_usage_mb:.1f}MB")
        
        if metric.cpu_usage_percent > self.thresholds['max_cpu_usage_percent']:
            alerts.append(f"High CPU usage: {metric.cpu_usage_percent:.1f}%")
        
        if alerts:
            self.logger.warning(f"Performance alerts: {'; '.join(alerts)}")
    
    def get_system_health(self) -> SystemHealth:
        """Calculate current system health metrics"""
        if not self.metrics_history:
            return SystemHealth(
                timestamp=datetime.now().isoformat(),
                avg_processing_time=0.0,
                avg_confidence=0.0,
                success_rate=0.0,
                memory_usage_mb=psutil.virtual_memory().used / 1024 / 1024,
                cpu_usage_percent=psutil.cpu_percent(),
                disk_usage_percent=psutil.disk_usage('/').percent,
                active_connections=0,
                error_count=len(self.error_log),
                alert_level='green'
            )
        
        # Calculate metrics from recent history (last 100 entries)
        recent_metrics = list(self.metrics_history)[-100:]
        
        avg_processing_time = sum(m.processing_time_ms for m in recent_metrics) / len(recent_metrics)
        avg_confidence = sum(m.confidence for m in recent_metrics) / len(recent_metrics)
        
        # Calculate success rate (non-error classifications)
        successful = sum(1 for m in recent_metrics if m.intent != 'error')
        success_rate = successful / len(recent_metrics)
        
        # Recent errors (last hour)
        recent_errors = [e for e in self.error_log 
                        if datetime.fromisoformat(e['timestamp']) > datetime.now() - timedelta(hours=1)]
        
        # Determine alert level
        alert_level = 'green'
        if (avg_processing_time > self.thresholds['max_processing_time_ms'] or
            avg_confidence < self.thresholds['min_confidence'] or
            success_rate < self.thresholds['min_success_rate']):
            alert_level = 'yellow'
        
        if (avg_processing_time > self.thresholds['max_processing_time_ms'] * 2 or
            success_rate < 0.8 or
            len(recent_errors) > 10):
            alert_level = 'red'
        
        health = SystemHealth(
            timestamp=datetime.now().isoformat(),
            avg_processing_time=avg_processing_time,
            avg_confidence=avg_confidence,
            success_rate=success_rate,
            memory_usage_mb=psutil.virtual_memory().used / 1024 / 1024,
            cpu_usage_percent=psutil.cpu_percent(),
            disk_usage_percent=psutil.disk_usage('/').percent,
            active_connections=0,  # Would need actual server connection count
            error_count=len(recent_errors),
            alert_level=alert_level
        )
        
        self.health_history.append(health)
        self.last_health_check = health
        
        return health
    
    def start_continuous_monitoring(self, interval_seconds: int = 60):
        """Start continuous system health monitoring"""
        if self.monitoring_active:
            print("⚠️  Monitoring already active")
            return
        
        self.monitoring_active = True
        
        def monitor_loop():
            while self.monitoring_active:
                try:
                    health = self.get_system_health()
                    
                    # Log health status
                    if health.alert_level == 'red':
                        self.logger.error(f"🚨 CRITICAL: System health alert - {health.alert_level}")
                    elif health.alert_level == 'yellow':
                        self.logger.warning(f"⚠️  WARNING: System health alert - {health.alert_level}")
                    else:
                        self.logger.info(f"✅ System health: {health.alert_level}")
                    
                    # Save health report
                    self.save_health_report()
                    
                except Exception as e:
                    self.logger.error(f"Monitoring error: {e}")
                
                time.sleep(interval_seconds)
        
        self.monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        self.monitor_thread.start()
        
        print(f"🔍 Continuous monitoring started (interval: {interval_seconds}s)")
    
    def stop_monitoring(self):
        """Stop continuous monitoring"""
        self.monitoring_active = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        print("🛑 Monitoring stopped")
    
    def save_health_report(self, filename: str = None):
        """Save current health report to file"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"health_report_{timestamp}.json"
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'current_health': asdict(self.last_health_check) if self.last_health_check else None,
            'recent_metrics': [asdict(m) for m in list(self.metrics_history)[-50:]],
            'recent_errors': list(self.error_log)[-20:],
            'thresholds': self.thresholds,
            'summary': {
                'total_classifications': len(self.metrics_history),
                'total_errors': len(self.error_log),
                'uptime_hours': 24,  # Would calculate actual uptime
                'avg_daily_requests': len(self.metrics_history) / max(1, len(self.health_history))
            }
        }
        
        os.makedirs('monitoring_reports', exist_ok=True)
        filepath = os.path.join('monitoring_reports', filename)
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"📊 Health report saved: {filepath}")
        return filepath
    
    def run_performance_test(self, test_cases: List[str] = None, iterations: int = 100):
        """Run performance test with monitoring"""
        if not test_cases:
            test_cases = [
                "I want to check my account balance",
                "My credit card was declined",
                "Transfer money to savings",
                "What are your business hours?",
                "I lost my debit card",
                "Help me with my PIN",
                "Cancel my last transaction",
                "Update my phone number"
            ]
        
        print(f"🧪 Running performance test ({iterations} iterations)")
        print(f"📝 Test cases: {len(test_cases)}")
        
        start_time = time.time()
        results = []
        
        for i in range(iterations):
            test_case = test_cases[i % len(test_cases)]
            result = self.classify_with_monitoring(test_case)
            results.append(result)
            
            if (i + 1) % 20 == 0:
                print(f"   Progress: {i + 1}/{iterations} ({((i + 1)/iterations)*100:.1f}%)")
        
        total_time = time.time() - start_time
        
        # Calculate performance statistics
        processing_times = [r['monitoring']['processing_time_ms'] for r in results if 'monitoring' in r]
        confidences = [r['confidence'] for r in results if r['intent'] != 'error']
        errors = [r for r in results if r['intent'] == 'error']
        
        stats = {
            'total_iterations': iterations,
            'total_time_seconds': total_time,
            'requests_per_second': iterations / total_time,
            'avg_processing_time_ms': sum(processing_times) / len(processing_times) if processing_times else 0,
            'max_processing_time_ms': max(processing_times) if processing_times else 0,
            'min_processing_time_ms': min(processing_times) if processing_times else 0,
            'avg_confidence': sum(confidences) / len(confidences) if confidences else 0,
            'error_rate': len(errors) / iterations,
            'success_rate': (iterations - len(errors)) / iterations
        }
        
        print(f"\n📊 Performance Test Results:")
        print(f"   Total Time: {total_time:.2f}s")
        print(f"   Requests/sec: {stats['requests_per_second']:.1f}")
        print(f"   Avg Processing: {stats['avg_processing_time_ms']:.2f}ms")
        print(f"   Avg Confidence: {stats['avg_confidence']:.3f}")
        print(f"   Success Rate: {stats['success_rate']*100:.1f}%")
        print(f"   Error Rate: {stats['error_rate']*100:.1f}%")
        
        # Save test report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_report = {
            'timestamp': datetime.now().isoformat(),
            'test_config': {
                'iterations': iterations,
                'test_cases': test_cases
            },
            'statistics': stats,
            'detailed_results': results[-10:]  # Last 10 results as examples
        }
        
        os.makedirs('monitoring_reports', exist_ok=True)
        test_filepath = os.path.join('monitoring_reports', f'performance_test_{timestamp}.json')
        
        with open(test_filepath, 'w') as f:
            json.dump(test_report, f, indent=2)
        
        print(f"📋 Test report saved: {test_filepath}")
        
        return stats

def main():
    """Main monitoring interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Production NLU Monitoring System')
    parser.add_argument('--test', action='store_true', help='Run performance test')
    parser.add_argument('--monitor', action='store_true', help='Start continuous monitoring')
    parser.add_argument('--health', action='store_true', help='Check current system health')
    parser.add_argument('--iterations', type=int, default=100, help='Test iterations')
    parser.add_argument('--interval', type=int, default=60, help='Monitoring interval (seconds)')
    
    args = parser.parse_args()
    
    # Initialize monitor
    monitor = ProductionMonitor()
    
    try:
        if args.test:
            monitor.run_performance_test(iterations=args.iterations)
        
        elif args.monitor:
            monitor.start_continuous_monitoring(interval_seconds=args.interval)
            print("Press Ctrl+C to stop monitoring...")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                monitor.stop_monitoring()
        
        elif args.health:
            health = monitor.get_system_health()
            print(f"\n🏥 System Health Report:")
            print(f"   Status: {health.alert_level.upper()}")
            print(f"   Memory: {health.memory_usage_mb:.1f}MB")
            print(f"   CPU: {health.cpu_usage_percent:.1f}%")
            print(f"   Disk: {health.disk_usage_percent:.1f}%")
            print(f"   Errors: {health.error_count}")
            monitor.save_health_report()
        
        else:
            # Interactive demo
            print("\n🔍 Production NLU Monitor - Interactive Demo")
            print("Enter text to classify (or 'quit' to exit):")
            
            while True:
                text = input("\n> ").strip()
                if text.lower() in ['quit', 'exit', 'q']:
                    break
                
                if text:
                    result = monitor.classify_with_monitoring(text)
                    print(f"   Intent: {result['intent']}")
                    print(f"   Confidence: {result['confidence']:.3f}")
                    print(f"   Processing: {result['monitoring']['processing_time_ms']:.2f}ms")
    
    except KeyboardInterrupt:
        print("\n👋 Monitoring stopped")
    
    finally:
        monitor.stop_monitoring()

if __name__ == "__main__":
    main()