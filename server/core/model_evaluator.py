import asyncio
import time
import logging
import json
import os
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed

from .llm_manager import CloudLLMManager
from .performance_monitor import performance_monitor

# Configure logging
logger = logging.getLogger(__name__)

@dataclass
class EvaluationTest:
    """Individual test case for model evaluation"""
    id: str
    intent: str
    prompt: str
    expected_keywords: List[str]
    complexity: str
    context: Optional[str] = None
    expected_length: Optional[int] = None

@dataclass
class ModelResult:
    """Result from a single model evaluation"""
    model: str
    provider: str
    response: str
    response_time: float
    tokens_used: int
    cost: float
    success: bool
    error: Optional[str] = None
    keyword_score: float = 0.0
    length_score: float = 0.0
    overall_score: float = 0.0

@dataclass
class EvaluationResult:
    """Complete evaluation result for a test"""
    test_id: str
    timestamp: datetime
    results: List[ModelResult]
    best_model: Optional[str] = None
    best_provider: Optional[str] = None

class ModelEvaluator:
    """Evaluate and compare different LLM models"""
    
    def __init__(self, llm_manager: CloudLLMManager):
        self.llm_manager = llm_manager
        self.test_cases = []
        self.evaluation_results = []
        
        # Load default test cases
        self._load_default_tests()
    
    def _load_default_tests(self):
        """Load default test cases for evaluation"""
        default_tests = [
            EvaluationTest(
                id="greeting_simple",
                intent="greeting",
                prompt="Hello, how are you?",
                expected_keywords=["hello", "hi", "good", "fine", "well"],
                complexity="simple",
                expected_length=50
            ),
            EvaluationTest(
                id="weather_query",
                intent="weather",
                prompt="What's the weather like today?",
                expected_keywords=["weather", "today", "temperature", "forecast"],
                complexity="simple",
                expected_length=100
            ),
            EvaluationTest(
                id="appointment_booking",
                intent="appointment",
                prompt="I need to schedule an appointment for next Tuesday at 2 PM",
                expected_keywords=["appointment", "schedule", "tuesday", "2 pm", "book"],
                complexity="medium",
                expected_length=150
            ),
            EvaluationTest(
                id="complex_inquiry",
                intent="inquiry",
                prompt="Can you explain the differences between various investment options and help me understand which might be best for my retirement planning?",
                expected_keywords=["investment", "retirement", "planning", "options", "differences"],
                complexity="complex",
                expected_length=300
            ),
            EvaluationTest(
                id="technical_support",
                intent="support",
                prompt="My computer is running slowly and I'm getting error messages. Can you help me troubleshoot?",
                expected_keywords=["computer", "slow", "error", "troubleshoot", "help"],
                complexity="medium",
                expected_length=200
            ),
            EvaluationTest(
                id="product_recommendation",
                intent="recommendation",
                prompt="I'm looking for a laptop for graphic design work. What would you recommend?",
                expected_keywords=["laptop", "graphic design", "recommend", "work"],
                complexity="medium",
                expected_length=250
            )
        ]
        
        self.test_cases.extend(default_tests)
        logger.info(f"Loaded {len(default_tests)} default test cases")
    
    def add_test_case(self, test: EvaluationTest):
        """Add a custom test case"""
        self.test_cases.append(test)
        logger.info(f"Added test case: {test.id}")
    
    def _calculate_keyword_score(self, response: str, expected_keywords: List[str]) -> float:
        """Calculate how well the response matches expected keywords"""
        if not expected_keywords:
            return 1.0
        
        response_lower = response.lower()
        matched_keywords = sum(1 for keyword in expected_keywords 
                             if keyword.lower() in response_lower)
        
        return matched_keywords / len(expected_keywords)
    
    def _calculate_length_score(self, response: str, expected_length: Optional[int]) -> float:
        """Calculate how well the response length matches expectations"""
        if expected_length is None:
            return 1.0
        
        actual_length = len(response)
        # Score based on how close to expected length (within 50% is good)
        ratio = min(actual_length, expected_length) / max(actual_length, expected_length)
        
        # Bonus for being close to expected length
        if 0.8 <= ratio <= 1.2:
            return 1.0
        elif 0.5 <= ratio <= 1.5:
            return 0.8
        else:
            return 0.5
    
    def _calculate_overall_score(self, keyword_score: float, length_score: float, 
                               response_time: float, success: bool) -> float:
        """Calculate overall score for a model result"""
        if not success:
            return 0.0
        
        # Weight factors
        keyword_weight = 0.4
        length_weight = 0.2
        speed_weight = 0.4
        
        # Speed score (faster is better, normalize to 0-1)
        # Assume 5 seconds is baseline, anything faster gets bonus
        speed_score = max(0, min(1, (5.0 - response_time) / 5.0 + 0.5))
        
        overall = (keyword_score * keyword_weight + 
                  length_score * length_weight + 
                  speed_score * speed_weight)
        
        return min(1.0, overall)
    
    async def _evaluate_single_model(self, test: EvaluationTest, 
                                   provider: str, model: str) -> ModelResult:
        """Evaluate a single model on a test case"""
        start_time = time.time()
        
        try:
            # Generate response using the LLM manager
            response = await self.llm_manager.generate_response(
                prompt=test.prompt,
                intent=test.intent,
                complexity=test.complexity,
                preferred_provider=provider
            )
            
            response_time = time.time() - start_time
            
            if response and response.content:
                # Calculate scores
                keyword_score = self._calculate_keyword_score(
                    response.content, test.expected_keywords
                )
                length_score = self._calculate_length_score(
                    response.content, test.expected_length
                )
                overall_score = self._calculate_overall_score(
                    keyword_score, length_score, response_time, True
                )
                
                # Record performance metric
                performance_monitor.record_request(
                    provider=provider,
                    model=model,
                    intent=test.intent,
                    response_time=response_time,
                    tokens_used=response.tokens_used or 0,
                    cost=response.cost or 0.0,
                    success=True,
                    complexity=test.complexity
                )
                
                return ModelResult(
                    model=model,
                    provider=provider,
                    response=response.content,
                    response_time=response_time,
                    tokens_used=response.tokens_used or 0,
                    cost=response.cost or 0.0,
                    success=True,
                    keyword_score=keyword_score,
                    length_score=length_score,
                    overall_score=overall_score
                )
            else:
                raise Exception("Empty response received")
                
        except Exception as e:
            response_time = time.time() - start_time
            error_msg = str(e)
            
            # Record failed performance metric
            performance_monitor.record_request(
                provider=provider,
                model=model,
                intent=test.intent,
                response_time=response_time,
                tokens_used=0,
                cost=0.0,
                success=False,
                error_message=error_msg,
                complexity=test.complexity
            )
            
            logger.error(f"Error evaluating {provider}/{model}: {error_msg}")
            
            return ModelResult(
                model=model,
                provider=provider,
                response="",
                response_time=response_time,
                tokens_used=0,
                cost=0.0,
                success=False,
                error=error_msg
            )
    
    async def evaluate_test(self, test: EvaluationTest, 
                          providers: List[str] = None) -> EvaluationResult:
        """Evaluate all available models on a single test case"""
        if providers is None:
            providers = list(self.llm_manager.providers.keys())
        
        logger.info(f"Evaluating test '{test.id}' with {len(providers)} providers")
        
        results = []
        
        # Evaluate each provider
        for provider_name in providers:
            provider = self.llm_manager.providers.get(provider_name)
            if not provider or not provider.is_available():
                logger.warning(f"Provider {provider_name} not available")
                continue
            
            # Get available models for this provider
            try:
                models = provider.get_available_models()
                if not models:
                    models = ["default"]
                
                # Test with the first available model
                model = models[0]
                result = await self._evaluate_single_model(test, provider_name, model)
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error getting models for {provider_name}: {e}")
        
        # Find best performing model
        best_model = None
        best_provider = None
        if results:
            successful_results = [r for r in results if r.success]
            if successful_results:
                best_result = max(successful_results, key=lambda x: x.overall_score)
                best_model = best_result.model
                best_provider = best_result.provider
        
        evaluation_result = EvaluationResult(
            test_id=test.id,
            timestamp=datetime.now(),
            results=results,
            best_model=best_model,
            best_provider=best_provider
        )
        
        self.evaluation_results.append(evaluation_result)
        return evaluation_result
    
    async def run_full_evaluation(self, providers: List[str] = None) -> Dict[str, Any]:
        """Run evaluation on all test cases"""
        logger.info(f"Starting full evaluation with {len(self.test_cases)} test cases")
        
        start_time = time.time()
        evaluation_results = []
        
        for test in self.test_cases:
            try:
                result = await self.evaluate_test(test, providers)
                evaluation_results.append(result)
                logger.info(f"Completed test '{test.id}' - Best: {result.best_provider}/{result.best_model}")
            except Exception as e:
                logger.error(f"Error evaluating test '{test.id}': {e}")
        
        total_time = time.time() - start_time
        
        # Generate summary report
        report = self._generate_evaluation_report(evaluation_results, total_time)
        
        logger.info(f"Full evaluation completed in {total_time:.2f} seconds")
        return report
    
    def _generate_evaluation_report(self, results: List[EvaluationResult], 
                                  total_time: float) -> Dict[str, Any]:
        """Generate comprehensive evaluation report"""
        # Provider performance summary
        provider_stats = {}
        provider_scores = {}
        
        for result in results:
            for model_result in result.results:
                provider = model_result.provider
                
                if provider not in provider_stats:
                    provider_stats[provider] = {
                        "total_tests": 0,
                        "successful_tests": 0,
                        "total_time": 0,
                        "total_cost": 0,
                        "total_tokens": 0
                    }
                    provider_scores[provider] = []
                
                stats = provider_stats[provider]
                stats["total_tests"] += 1
                stats["total_time"] += model_result.response_time
                stats["total_cost"] += model_result.cost
                stats["total_tokens"] += model_result.tokens_used
                
                if model_result.success:
                    stats["successful_tests"] += 1
                    provider_scores[provider].append(model_result.overall_score)
        
        # Calculate averages and rankings
        provider_rankings = []
        for provider, stats in provider_stats.items():
            scores = provider_scores[provider]
            avg_score = statistics.mean(scores) if scores else 0
            success_rate = (stats["successful_tests"] / stats["total_tests"]) * 100
            avg_response_time = stats["total_time"] / stats["total_tests"]
            
            provider_rankings.append({
                "provider": provider,
                "avg_score": avg_score,
                "success_rate": success_rate,
                "avg_response_time": avg_response_time,
                "total_cost": stats["total_cost"],
                "total_tokens": stats["total_tokens"]
            })
        
        # Sort by average score
        provider_rankings.sort(key=lambda x: x["avg_score"], reverse=True)
        
        # Test complexity analysis
        complexity_analysis = {}
        for result in results:
            test = next(t for t in self.test_cases if t.id == result.test_id)
            complexity = test.complexity
            
            if complexity not in complexity_analysis:
                complexity_analysis[complexity] = {
                    "tests": 0,
                    "best_providers": []
                }
            
            complexity_analysis[complexity]["tests"] += 1
            if result.best_provider:
                complexity_analysis[complexity]["best_providers"].append(result.best_provider)
        
        # Count best provider frequency by complexity
        for complexity, data in complexity_analysis.items():
            provider_counts = {}
            for provider in data["best_providers"]:
                provider_counts[provider] = provider_counts.get(provider, 0) + 1
            data["provider_frequency"] = provider_counts
        
        return {
            "timestamp": datetime.now().isoformat(),
            "evaluation_duration": total_time,
            "total_tests": len(results),
            "provider_rankings": provider_rankings,
            "complexity_analysis": complexity_analysis,
            "detailed_results": [
                {
                    "test_id": r.test_id,
                    "best_provider": r.best_provider,
                    "best_model": r.best_model,
                    "results": [asdict(mr) for mr in r.results]
                }
                for r in results
            ],
            "recommendations": self._generate_recommendations(provider_rankings, complexity_analysis)
        }
    
    def _generate_recommendations(self, provider_rankings: List[Dict], 
                                complexity_analysis: Dict) -> Dict[str, str]:
        """Generate recommendations based on evaluation results"""
        recommendations = {}
        
        if provider_rankings:
            best_overall = provider_rankings[0]
            recommendations["best_overall"] = f"{best_overall['provider']} (Score: {best_overall['avg_score']:.2f})"
            
            # Find most cost-effective
            cost_effective = min(provider_rankings, key=lambda x: x['total_cost'])
            recommendations["most_cost_effective"] = f"{cost_effective['provider']} (Cost: ${cost_effective['total_cost']:.4f})"
            
            # Find fastest
            fastest = min(provider_rankings, key=lambda x: x['avg_response_time'])
            recommendations["fastest"] = f"{fastest['provider']} (Avg: {fastest['avg_response_time']:.2f}s)"
        
        # Complexity-specific recommendations
        for complexity, data in complexity_analysis.items():
            if data.get("provider_frequency"):
                best_for_complexity = max(data["provider_frequency"].items(), key=lambda x: x[1])
                recommendations[f"best_for_{complexity}"] = f"{best_for_complexity[0]} ({best_for_complexity[1]} wins)"
        
        return recommendations
    
    def export_evaluation_results(self, filename: str = None) -> str:
        """Export evaluation results to file"""
        if filename is None:
            filename = f"model_evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_data = {
            "export_timestamp": datetime.now().isoformat(),
            "test_cases": [asdict(test) for test in self.test_cases],
            "evaluation_results": [
                {
                    "test_id": result.test_id,
                    "timestamp": result.timestamp.isoformat(),
                    "best_model": result.best_model,
                    "best_provider": result.best_provider,
                    "results": [asdict(mr) for mr in result.results]
                }
                for result in self.evaluation_results
            ]
        }
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        logger.info(f"Evaluation results exported to {filename}")
        return filename