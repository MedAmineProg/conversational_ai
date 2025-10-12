import time
import logging
import json
import os
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from collections import defaultdict
import threading

# Configure logging
logger = logging.getLogger(__name__)

@dataclass
class PerformanceMetric:
    """Individual performance measurement"""
    timestamp: datetime
    provider: str
    model: str
    intent: str
    response_time: float
    tokens_used: int
    cost: float
    success: bool
    error_message: Optional[str] = None
    memory_used_mb: Optional[float] = None
    gpu_memory_used_mb: Optional[float] = None
    device: Optional[str] = None
    quantization: Optional[str] = None
    complexity: Optional[str] = None

@dataclass
class ProviderStats:
    """Aggregated statistics for a provider"""
    provider: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    avg_response_time: float
    min_response_time: float
    max_response_time: float
    total_tokens: int
    total_cost: float
    avg_memory_mb: Optional[float] = None
    avg_gpu_memory_mb: Optional[float] = None
    success_rate: float = 0.0
    requests_per_minute: float = 0.0

class PerformanceMonitor:
    """Monitor and analyze LLM provider performance"""
    
    def __init__(self, log_file: str = "performance_metrics.json"):
        self.metrics: List[PerformanceMetric] = []
        self.log_file = log_file
        self.lock = threading.Lock()
        self.session_start = datetime.now()
        
        # Load existing metrics if available
        self._load_metrics()
    
    def _load_metrics(self):
        """Load existing metrics from file"""
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, 'r') as f:
                    data = json.load(f)
                    for metric_data in data:
                        # Convert timestamp string back to datetime
                        metric_data['timestamp'] = datetime.fromisoformat(metric_data['timestamp'])
                        self.metrics.append(PerformanceMetric(**metric_data))
                logger.info(f"Loaded {len(self.metrics)} existing performance metrics")
            except Exception as e:
                logger.warning(f"Could not load existing metrics: {e}")
    
    def _save_metrics(self):
        """Save metrics to file"""
        try:
            # Convert metrics to serializable format
            serializable_metrics = []
            for metric in self.metrics:
                metric_dict = asdict(metric)
                metric_dict['timestamp'] = metric.timestamp.isoformat()
                serializable_metrics.append(metric_dict)
            
            with open(self.log_file, 'w') as f:
                json.dump(serializable_metrics, f, indent=2)
        except Exception as e:
            logger.error(f"Could not save metrics: {e}")
    
    def record_request(self, provider: str, model: str, intent: str, 
                      response_time: float, tokens_used: int, cost: float,
                      success: bool, error_message: str = None,
                      memory_used_mb: float = None, gpu_memory_used_mb: float = None,
                      device: str = None, quantization: str = None,
                      complexity: str = None):
        """Record a performance metric"""
        with self.lock:
            metric = PerformanceMetric(
                timestamp=datetime.now(),
                provider=provider,
                model=model,
                intent=intent,
                response_time=response_time,
                tokens_used=tokens_used,
                cost=cost,
                success=success,
                error_message=error_message,
                memory_used_mb=memory_used_mb,
                gpu_memory_used_mb=gpu_memory_used_mb,
                device=device,
                quantization=quantization,
                complexity=complexity
            )
            
            self.metrics.append(metric)
            
            # Save metrics periodically (every 10 requests)
            if len(self.metrics) % 10 == 0:
                self._save_metrics()
            
            logger.debug(f"Recorded metric: {provider}/{model} - {response_time:.2f}s, {tokens_used} tokens")
    
    def get_provider_stats(self, provider: str = None, 
                          time_window: timedelta = None) -> Dict[str, ProviderStats]:
        """Get aggregated statistics for providers"""
        with self.lock:
            # Filter metrics by time window if specified
            filtered_metrics = self.metrics
            if time_window:
                cutoff_time = datetime.now() - time_window
                filtered_metrics = [m for m in self.metrics if m.timestamp >= cutoff_time]
            
            # Filter by provider if specified
            if provider:
                filtered_metrics = [m for m in filtered_metrics if m.provider == provider]
            
            # Group by provider
            provider_metrics = defaultdict(list)
            for metric in filtered_metrics:
                provider_metrics[metric.provider].append(metric)
            
            # Calculate statistics
            stats = {}
            for prov, metrics in provider_metrics.items():
                if not metrics:
                    continue
                
                successful = [m for m in metrics if m.success]
                failed = [m for m in metrics if not m.success]
                
                response_times = [m.response_time for m in successful]
                tokens = [m.tokens_used for m in successful]
                costs = [m.cost for m in successful]
                memory_usage = [m.memory_used_mb for m in successful if m.memory_used_mb is not None]
                gpu_memory_usage = [m.gpu_memory_used_mb for m in successful if m.gpu_memory_used_mb is not None]
                
                # Calculate time-based metrics
                if time_window and metrics:
                    time_span_minutes = time_window.total_seconds() / 60
                    requests_per_minute = len(metrics) / time_span_minutes if time_span_minutes > 0 else 0
                else:
                    # Calculate for session duration
                    session_duration = (datetime.now() - self.session_start).total_seconds() / 60
                    requests_per_minute = len(metrics) / session_duration if session_duration > 0 else 0
                
                stats[prov] = ProviderStats(
                    provider=prov,
                    total_requests=len(metrics),
                    successful_requests=len(successful),
                    failed_requests=len(failed),
                    avg_response_time=sum(response_times) / len(response_times) if response_times else 0,
                    min_response_time=min(response_times) if response_times else 0,
                    max_response_time=max(response_times) if response_times else 0,
                    total_tokens=sum(tokens),
                    total_cost=sum(costs),
                    avg_memory_mb=sum(memory_usage) / len(memory_usage) if memory_usage else None,
                    avg_gpu_memory_mb=sum(gpu_memory_usage) / len(gpu_memory_usage) if gpu_memory_usage else None,
                    success_rate=(len(successful) / len(metrics)) * 100 if metrics else 0,
                    requests_per_minute=requests_per_minute
                )
            
            return stats
    
    def get_comparison_report(self, time_window: timedelta = None) -> Dict[str, Any]:
        """Generate a comprehensive comparison report"""
        stats = self.get_provider_stats(time_window=time_window)
        
        if not stats:
            return {"error": "No data available for comparison"}
        
        # Separate local and cloud providers
        local_providers = {k: v for k, v in stats.items() if k == "local_llm"}
        cloud_providers = {k: v for k, v in stats.items() if k != "local_llm"}
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "time_window": str(time_window) if time_window else "All time",
            "summary": {
                "total_providers": len(stats),
                "local_providers": len(local_providers),
                "cloud_providers": len(cloud_providers)
            },
            "provider_stats": {k: asdict(v) for k, v in stats.items()},
            "comparisons": {}
        }
        
        # Performance comparisons
        if local_providers and cloud_providers:
            local_avg_time = sum(p.avg_response_time for p in local_providers.values()) / len(local_providers)
            cloud_avg_time = sum(p.avg_response_time for p in cloud_providers.values()) / len(cloud_providers)
            
            local_success_rate = sum(p.success_rate for p in local_providers.values()) / len(local_providers)
            cloud_success_rate = sum(p.success_rate for p in cloud_providers.values()) / len(cloud_providers)
            
            local_total_cost = sum(p.total_cost for p in local_providers.values())
            cloud_total_cost = sum(p.total_cost for p in cloud_providers.values())
            
            report["comparisons"] = {
                "response_time": {
                    "local_avg": local_avg_time,
                    "cloud_avg": cloud_avg_time,
                    "local_faster": local_avg_time < cloud_avg_time,
                    "difference_seconds": abs(local_avg_time - cloud_avg_time)
                },
                "success_rate": {
                    "local_rate": local_success_rate,
                    "cloud_rate": cloud_success_rate,
                    "local_better": local_success_rate > cloud_success_rate
                },
                "cost": {
                    "local_total": local_total_cost,
                    "cloud_total": cloud_total_cost,
                    "savings_with_local": cloud_total_cost - local_total_cost
                }
            }
        
        return report
    
    def get_intent_performance(self, intent: str = None) -> Dict[str, Any]:
        """Get performance breakdown by intent"""
        with self.lock:
            filtered_metrics = self.metrics
            if intent:
                filtered_metrics = [m for m in self.metrics if m.intent == intent]
            
            # Group by intent and provider
            intent_stats = defaultdict(lambda: defaultdict(list))
            for metric in filtered_metrics:
                intent_stats[metric.intent][metric.provider].append(metric)
            
            result = {}
            for intent_name, providers in intent_stats.items():
                result[intent_name] = {}
                for provider, metrics in providers.items():
                    successful = [m for m in metrics if m.success]
                    if successful:
                        avg_time = sum(m.response_time for m in successful) / len(successful)
                        avg_tokens = sum(m.tokens_used for m in successful) / len(successful)
                        success_rate = (len(successful) / len(metrics)) * 100
                        
                        result[intent_name][provider] = {
                            "requests": len(metrics),
                            "success_rate": success_rate,
                            "avg_response_time": avg_time,
                            "avg_tokens": avg_tokens
                        }
            
            return result
    
    def export_metrics(self, filename: str = None) -> str:
        """Export metrics to a file"""
        if filename is None:
            filename = f"performance_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        report = {
            "export_timestamp": datetime.now().isoformat(),
            "session_start": self.session_start.isoformat(),
            "total_metrics": len(self.metrics),
            "provider_stats": {k: asdict(v) for k, v in self.get_provider_stats().items()},
            "comparison_report": self.get_comparison_report(),
            "intent_performance": self.get_intent_performance()
        }
        
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Performance metrics exported to {filename}")
        return filename
    
    def clear_old_metrics(self, days: int = 30):
        """Clear metrics older than specified days"""
        with self.lock:
            cutoff_date = datetime.now() - timedelta(days=days)
            old_count = len(self.metrics)
            self.metrics = [m for m in self.metrics if m.timestamp >= cutoff_date]
            new_count = len(self.metrics)
            
            if old_count != new_count:
                logger.info(f"Cleared {old_count - new_count} old metrics (older than {days} days)")
                self._save_metrics()

# Global performance monitor instance
performance_monitor = PerformanceMonitor()