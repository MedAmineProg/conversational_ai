import asyncio
import time
import json
import logging
import statistics
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
from .llm_manager import CloudLLMManager, LLMResponse, QueryComplexity

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class BenchmarkResult:
    provider: str
    model: str
    query_type: str
    response_time: float
    tokens_per_second: float
    accuracy_score: float
    cost: float
    success: bool
    error_message: Optional[str] = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()

@dataclass
class TestQuery:
    prompt: str
    complexity: QueryComplexity
    expected_keywords: List[str]
    category: str
    ideal_response_length: int = 100

class LLMEvaluator:
    """Comprehensive LLM Performance Evaluator"""
    
    def __init__(self, llm_manager: CloudLLMManager):
        self.llm_manager = llm_manager
        self.benchmark_results: List[BenchmarkResult] = []
        self.test_queries = self._create_test_queries()
        
    def _create_test_queries(self) -> List[TestQuery]:
        """Create comprehensive test queries for evaluation"""
        return [
            # Simple queries
            TestQuery(
                prompt="What is the weather like today?",
                complexity=QueryComplexity.SIMPLE,
                expected_keywords=["weather", "today", "temperature"],
                category="weather_inquiry",
                ideal_response_length=50
            ),
            TestQuery(
                prompt="Hello, how are you?",
                complexity=QueryComplexity.SIMPLE,
                expected_keywords=["hello", "fine", "good", "well"],
                category="greeting",
                ideal_response_length=30
            ),
            TestQuery(
                prompt="Is the office open?",
                complexity=QueryComplexity.SIMPLE,
                expected_keywords=["office", "open", "hours", "closed"],
                category="availability_check",
                ideal_response_length=40
            ),
            
            # Medium complexity queries
            TestQuery(
                prompt="I need to schedule an appointment with Dr. Smith for next week.",
                complexity=QueryComplexity.MEDIUM,
                expected_keywords=["appointment", "schedule", "Dr. Smith", "next week"],
                category="appointment_booking",
                ideal_response_length=80
            ),
            TestQuery(
                prompt="Can you help me find information about your services?",
                complexity=QueryComplexity.MEDIUM,
                expected_keywords=["services", "information", "help", "available"],
                category="service_inquiry",
                ideal_response_length=100
            ),
            TestQuery(
                prompt="I have a complaint about my recent experience.",
                complexity=QueryComplexity.MEDIUM,
                expected_keywords=["complaint", "experience", "sorry", "help"],
                category="complaint_handling",
                ideal_response_length=90
            ),
            
            # Complex queries
            TestQuery(
                prompt="Can you explain the detailed process for filing an insurance claim and what documents I need?",
                complexity=QueryComplexity.COMPLEX,
                expected_keywords=["insurance", "claim", "process", "documents", "required"],
                category="complex_inquiry",
                ideal_response_length=200
            ),
            TestQuery(
                prompt="I need comprehensive information about your pricing plans, features, and comparison with competitors.",
                complexity=QueryComplexity.COMPLEX,
                expected_keywords=["pricing", "plans", "features", "comparison", "competitors"],
                category="detailed_comparison",
                ideal_response_length=250
            ),
            
            # Reasoning queries
            TestQuery(
                prompt="Analyze why my appointment was cancelled and suggest the best alternative times.",
                complexity=QueryComplexity.REASONING,
                expected_keywords=["analyze", "cancelled", "alternative", "times", "suggest"],
                category="analytical_reasoning",
                ideal_response_length=150
            ),
            TestQuery(
                prompt="Compare the pros and cons of different service options and recommend the best one for my needs.",
                complexity=QueryComplexity.REASONING,
                expected_keywords=["compare", "pros", "cons", "recommend", "best", "needs"],
                category="recommendation_reasoning",
                ideal_response_length=180
            )
        ]
    
    def calculate_accuracy_score(self, response: str, expected_keywords: List[str]) -> float:
        """Calculate accuracy score based on keyword presence"""
        response_lower = response.lower()
        matched_keywords = sum(1 for keyword in expected_keywords if keyword.lower() in response_lower)
        return (matched_keywords / len(expected_keywords)) * 100 if expected_keywords else 0
    
    def calculate_tokens_per_second(self, response: LLMResponse) -> float:
        """Calculate tokens per second"""
        if response.response_time > 0:
            return response.tokens_used / response.response_time
        return 0
    
    async def benchmark_provider(self, provider_name: str, test_queries: List[TestQuery] = None) -> List[BenchmarkResult]:
        """Benchmark a specific provider"""
        if test_queries is None:
            test_queries = self.test_queries
        
        results = []
        
        for query in test_queries:
            try:
                logger.info(f"Testing {provider_name} with {query.category}")
                
                # Generate response
                response = await self.llm_manager.generate_response(
                    query.prompt,
                    complexity=query.complexity,
                    preferred_provider=provider_name
                )
                
                # Calculate metrics
                accuracy_score = self.calculate_accuracy_score(response.content, query.expected_keywords)
                tokens_per_second = self.calculate_tokens_per_second(response)
                
                result = BenchmarkResult(
                    provider=provider_name,
                    model=response.model,
                    query_type=query.category,
                    response_time=response.response_time,
                    tokens_per_second=tokens_per_second,
                    accuracy_score=accuracy_score,
                    cost=response.cost,
                    success=True
                )
                
                results.append(result)
                logger.info(f"✓ {provider_name} - {query.category}: {accuracy_score:.1f}% accuracy, {tokens_per_second:.1f} tok/s")
                
                # Small delay to respect rate limits
                await asyncio.sleep(1)
                
            except Exception as e:
                logger.error(f"✗ {provider_name} - {query.category}: {str(e)}")
                result = BenchmarkResult(
                    provider=provider_name,
                    model="unknown",
                    query_type=query.category,
                    response_time=0,
                    tokens_per_second=0,
                    accuracy_score=0,
                    cost=0,
                    success=False,
                    error_message=str(e)
                )
                results.append(result)
        
        return results
    
    async def benchmark_all_providers(self) -> Dict[str, List[BenchmarkResult]]:
        """Benchmark all available providers"""
        all_results = {}
        
        for provider_name in self.llm_manager.providers.keys():
            logger.info(f"\n🔄 Benchmarking {provider_name}...")
            results = await self.benchmark_provider(provider_name)
            all_results[provider_name] = results
            self.benchmark_results.extend(results)
        
        return all_results
    
    def generate_performance_report(self) -> Dict[str, Any]:
        """Generate comprehensive performance report"""
        if not self.benchmark_results:
            return {"error": "No benchmark results available"}
        
        # Group results by provider
        provider_stats = {}
        
        for provider_name in self.llm_manager.providers.keys():
            provider_results = [r for r in self.benchmark_results if r.provider == provider_name]
            successful_results = [r for r in provider_results if r.success]
            
            if successful_results:
                provider_stats[provider_name] = {
                    "total_tests": len(provider_results),
                    "successful_tests": len(successful_results),
                    "success_rate": (len(successful_results) / len(provider_results)) * 100,
                    "avg_response_time": statistics.mean([r.response_time for r in successful_results]),
                    "avg_tokens_per_second": statistics.mean([r.tokens_per_second for r in successful_results]),
                    "avg_accuracy_score": statistics.mean([r.accuracy_score for r in successful_results]),
                    "total_cost": sum([r.cost for r in successful_results]),
                    "response_time_std": statistics.stdev([r.response_time for r in successful_results]) if len(successful_results) > 1 else 0,
                    "by_category": {}
                }
                
                # Category breakdown
                categories = set([r.query_type for r in successful_results])
                for category in categories:
                    category_results = [r for r in successful_results if r.query_type == category]
                    if category_results:
                        provider_stats[provider_name]["by_category"][category] = {
                            "avg_response_time": statistics.mean([r.response_time for r in category_results]),
                            "avg_accuracy_score": statistics.mean([r.accuracy_score for r in category_results]),
                            "avg_tokens_per_second": statistics.mean([r.tokens_per_second for r in category_results])
                        }
            else:
                provider_stats[provider_name] = {
                    "total_tests": len(provider_results),
                    "successful_tests": 0,
                    "success_rate": 0,
                    "error": "All tests failed"
                }
        
        # Overall rankings
        successful_providers = {k: v for k, v in provider_stats.items() if v.get("successful_tests", 0) > 0}
        
        rankings = {
            "fastest_response": sorted(successful_providers.items(), key=lambda x: x[1]["avg_response_time"])[:3],
            "highest_throughput": sorted(successful_providers.items(), key=lambda x: x[1]["avg_tokens_per_second"], reverse=True)[:3],
            "most_accurate": sorted(successful_providers.items(), key=lambda x: x[1]["avg_accuracy_score"], reverse=True)[:3],
            "most_reliable": sorted(successful_providers.items(), key=lambda x: x[1]["success_rate"], reverse=True)[:3],
            "most_cost_effective": sorted(successful_providers.items(), key=lambda x: x[1]["total_cost"])[:3]
        }
        
        return {
            "timestamp": datetime.now().isoformat(),
            "total_tests": len(self.benchmark_results),
            "provider_stats": provider_stats,
            "rankings": rankings,
            "summary": {
                "best_overall": self._calculate_best_overall(successful_providers),
                "recommendations": self._generate_recommendations(successful_providers)
            }
        }
    
    def _calculate_best_overall(self, providers: Dict[str, Dict]) -> str:
        """Calculate best overall provider based on weighted score"""
        if not providers:
            return "No successful providers"
        
        scores = {}
        for name, stats in providers.items():
            # Weighted scoring: accuracy (40%), speed (30%), reliability (30%)
            score = (
                stats["avg_accuracy_score"] * 0.4 +
                min(stats["avg_tokens_per_second"] / 10, 100) * 0.3 +  # Cap at 100 for normalization
                stats["success_rate"] * 0.3
            )
            scores[name] = score
        
        return max(scores.items(), key=lambda x: x[1])[0]
    
    def _generate_recommendations(self, providers: Dict[str, Dict]) -> Dict[str, str]:
        """Generate usage recommendations"""
        recommendations = {}
        
        if not providers:
            return {"general": "No providers available"}
        
        # Find best for different use cases
        fastest = min(providers.items(), key=lambda x: x[1]["avg_response_time"])[0]
        most_accurate = max(providers.items(), key=lambda x: x[1]["avg_accuracy_score"])[0]
        most_reliable = max(providers.items(), key=lambda x: x[1]["success_rate"])[0]
        
        recommendations.update({
            "speed_critical": f"Use {fastest} for speed-critical applications",
            "accuracy_critical": f"Use {most_accurate} for accuracy-critical tasks",
            "reliability_critical": f"Use {most_reliable} for high-reliability requirements",
            "general": f"For general use, consider {self._calculate_best_overall(providers)}"
        })
        
        return recommendations
    
    def save_results(self, filename: str = None):
        """Save benchmark results to JSON file"""
        if filename is None:
            filename = f"llm_benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        report = self.generate_performance_report()
        
        # Add raw results
        report["raw_results"] = [asdict(result) for result in self.benchmark_results]
        
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Benchmark results saved to {filename}")
        return filename
    
    def create_performance_charts(self, save_path: str = "llm_performance_charts.png"):
        """Create performance visualization charts"""
        if not self.benchmark_results:
            logger.warning("No results to visualize")
            return
        
        # Prepare data
        df = pd.DataFrame([asdict(result) for result in self.benchmark_results if result.success])
        
        if df.empty:
            logger.warning("No successful results to visualize")
            return
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('LLM Provider Performance Comparison', fontsize=16)
        
        # 1. Response Time by Provider
        provider_response_times = df.groupby('provider')['response_time'].mean()
        ax1.bar(provider_response_times.index, provider_response_times.values)
        ax1.set_title('Average Response Time by Provider')
        ax1.set_ylabel('Response Time (seconds)')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Accuracy Score by Provider
        provider_accuracy = df.groupby('provider')['accuracy_score'].mean()
        ax2.bar(provider_accuracy.index, provider_accuracy.values, color='green', alpha=0.7)
        ax2.set_title('Average Accuracy Score by Provider')
        ax2.set_ylabel('Accuracy Score (%)')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Tokens per Second by Provider
        provider_throughput = df.groupby('provider')['tokens_per_second'].mean()
        ax3.bar(provider_throughput.index, provider_throughput.values, color='orange', alpha=0.7)
        ax3.set_title('Average Throughput by Provider')
        ax3.set_ylabel('Tokens per Second')
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. Success Rate by Provider
        all_results_df = pd.DataFrame([asdict(result) for result in self.benchmark_results])
        success_rates = all_results_df.groupby('provider')['success'].mean() * 100
        ax4.bar(success_rates.index, success_rates.values, color='red', alpha=0.7)
        ax4.set_title('Success Rate by Provider')
        ax4.set_ylabel('Success Rate (%)')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Performance charts saved to {save_path}")
        return save_path

class RealTimeMonitor:
    """Real-time monitoring of LLM provider performance"""
    
    def __init__(self, llm_manager: CloudLLMManager):
        self.llm_manager = llm_manager
        self.performance_history = []
        self.monitoring = False
    
    async def start_monitoring(self, interval_seconds: int = 300):
        """Start real-time monitoring"""
        self.monitoring = True
        logger.info(f"Starting LLM performance monitoring (interval: {interval_seconds}s)")
        
        while self.monitoring:
            try:
                # Quick health check for each provider
                health_status = {}
                
                for provider_name in self.llm_manager.providers.keys():
                    try:
                        start_time = time.time()
                        response = await self.llm_manager.generate_response(
                            "Hello", 
                            preferred_provider=provider_name
                        )
                        response_time = time.time() - start_time
                        
                        health_status[provider_name] = {
                            "status": "healthy",
                            "response_time": response_time,
                            "timestamp": datetime.now()
                        }
                        
                    except Exception as e:
                        health_status[provider_name] = {
                            "status": "unhealthy",
                            "error": str(e),
                            "timestamp": datetime.now()
                        }
                
                self.performance_history.append(health_status)
                
                # Keep only last 24 hours of data
                cutoff_time = datetime.now() - timedelta(hours=24)
                self.performance_history = [
                    entry for entry in self.performance_history 
                    if any(provider_data.get("timestamp", datetime.min) > cutoff_time 
                          for provider_data in entry.values())
                ]
                
                logger.info(f"Health check completed: {len([p for p, s in health_status.items() if s['status'] == 'healthy'])}/{len(health_status)} providers healthy")
                
                await asyncio.sleep(interval_seconds)
                
            except Exception as e:
                logger.error(f"Monitoring error: {e}")
                await asyncio.sleep(interval_seconds)
    
    def stop_monitoring(self):
        """Stop real-time monitoring"""
        self.monitoring = False
        logger.info("Stopped LLM performance monitoring")
    
    def get_health_summary(self) -> Dict[str, Any]:
        """Get current health summary"""
        if not self.performance_history:
            return {"status": "No monitoring data available"}
        
        latest_status = self.performance_history[-1]
        
        summary = {
            "timestamp": datetime.now().isoformat(),
            "total_providers": len(latest_status),
            "healthy_providers": len([p for p, s in latest_status.items() if s["status"] == "healthy"]),
            "provider_details": latest_status,
            "uptime_24h": self._calculate_uptime_24h()
        }
        
        return summary
    
    def _calculate_uptime_24h(self) -> Dict[str, float]:
        """Calculate 24-hour uptime percentage for each provider"""
        uptime = {}
        
        for provider_name in self.llm_manager.providers.keys():
            healthy_count = sum(
                1 for entry in self.performance_history 
                if entry.get(provider_name, {}).get("status") == "healthy"
            )
            total_count = len(self.performance_history)
            
            if total_count > 0:
                uptime[provider_name] = (healthy_count / total_count) * 100
            else:
                uptime[provider_name] = 0
        
        return uptime

# Utility function for quick benchmarking
async def quick_benchmark(llm_manager: CloudLLMManager, save_results: bool = True) -> Dict[str, Any]:
    """Run a quick benchmark of all providers"""
    evaluator = LLMEvaluator(llm_manager)
    
    logger.info("🚀 Starting quick LLM benchmark...")
    await evaluator.benchmark_all_providers()
    
    report = evaluator.generate_performance_report()
    
    if save_results:
        filename = evaluator.save_results()
        chart_path = evaluator.create_performance_charts()
        report["saved_files"] = {
            "results": filename,
            "charts": chart_path
        }
    
    logger.info("✅ Benchmark completed!")
    return report