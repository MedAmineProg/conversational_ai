#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM Integration Test Script

This script demonstrates and tests the LLM integration system for the Call Assistant.
It includes provider setup, basic testing, and performance benchmarking.

Usage:
    python test_llm_integration.py
"""

import asyncio
import os
import sys
import logging

# Set UTF-8 encoding for Windows console
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')
from typing import Dict, Any

# Add the server directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm_manager import CloudLLMManager, QueryComplexity
from core.llm_evaluator import LLMEvaluator, quick_benchmark
from core.llm_config import LLMConfig, print_setup_guide, create_sample_config_file

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class LLMIntegrationTester:
    """Comprehensive LLM Integration Tester"""
    
    def __init__(self):
        self.config = LLMConfig()
        self.llm_manager = None
        self.evaluator = None
    
    async def setup(self):
        """Setup LLM manager and evaluator"""
        try:
            self.llm_manager = CloudLLMManager()
            # CloudLLMManager handles configuration internally
            self.evaluator = LLMEvaluator(self.llm_manager)
            logger.info("✅ LLM Integration setup completed")
            return True
        except Exception as e:
            logger.error(f"❌ Setup failed: {e}")
            return False
    
    def check_configuration(self) -> Dict[str, Any]:
        """Check current configuration status"""
        logger.info("🔍 Checking LLM configuration...")
        
        config_summary = self.config.get_config_summary()
        validation_results = self.config.validate_config()
        
        print("\n📊 Configuration Summary:")
        print(f"  Total providers: {config_summary['total_providers']}")
        print(f"  Enabled providers: {config_summary['enabled_providers']}")
        print(f"  Valid providers: {config_summary['valid_providers']}")
        
        print("\n📋 Provider Status:")
        for provider, is_valid in validation_results.items():
            config = self.config.get_provider_config(provider)
            status = "✅" if is_valid and config.enabled else "❌" if not is_valid else "⚠️"
            enabled_status = "enabled" if config.enabled else "disabled"
            print(f"  {status} {provider}: {enabled_status} ({'valid' if is_valid else 'invalid'})")
        
        return config_summary
    
    async def test_basic_functionality(self) -> bool:
        """Test basic LLM functionality"""
        if not self.llm_manager:
            logger.error("LLM Manager not initialized")
            return False
        
        logger.info("🧪 Testing basic LLM functionality...")
        
        test_queries = [
            ("Hello, how are you?", QueryComplexity.SIMPLE),
            ("What services do you offer?", QueryComplexity.MEDIUM),
            ("Can you help me schedule an appointment?", QueryComplexity.MEDIUM)
        ]
        
        success_count = 0
        total_tests = len(test_queries)
        
        for i, (query, complexity) in enumerate(test_queries, 1):
            try:
                print(f"\n🔄 Test {i}/{total_tests}: {query}")
                
                response = await self.llm_manager.generate_response(query, complexity=complexity)
                
                print(f"  ✅ Provider: {response.provider}")
                print(f"  ✅ Model: {response.model}")
                print(f"  ✅ Response time: {response.response_time:.2f}s")
                print(f"  ✅ Tokens: {response.tokens_used}")
                print(f"  ✅ Response: {response.content[:100]}...")
                
                success_count += 1
                
            except Exception as e:
                print(f"  ❌ Test failed: {e}")
        
        success_rate = (success_count / total_tests) * 100
        print(f"\n📊 Basic functionality test results: {success_count}/{total_tests} ({success_rate:.1f}%) passed")
        
        return success_count > 0
    
    async def test_provider_fallback(self) -> bool:
        """Test provider fallback mechanism"""
        if not self.llm_manager:
            logger.error("LLM Manager not initialized")
            return False
        
        logger.info("🔄 Testing provider fallback mechanism...")
        
        # Test with a non-existent provider to trigger fallback
        try:
            response = await self.llm_manager.generate_response(
                "Test fallback mechanism",
                preferred_provider="non_existent_provider"
            )
            
            print(f"✅ Fallback successful - Used provider: {response.provider}")
            return True
            
        except Exception as e:
            print(f"❌ Fallback test failed: {e}")
            return False
    
    async def run_performance_benchmark(self) -> Dict[str, Any]:
        """Run comprehensive performance benchmark"""
        if not self.evaluator:
            logger.error("Evaluator not initialized")
            return {}
        
        logger.info("🚀 Running performance benchmark...")
        
        try:
            # Run quick benchmark
            report = await quick_benchmark(self.llm_manager, save_results=True)
            
            print("\n📊 Benchmark Results Summary:")
            
            if 'provider_stats' in report:
                for provider, stats in report['provider_stats'].items():
                    if stats.get('successful_tests', 0) > 0:
                        print(f"\n🔹 {provider.upper()}:")
                        print(f"  Success rate: {stats['success_rate']:.1f}%")
                        print(f"  Avg response time: {stats['avg_response_time']:.2f}s")
                        print(f"  Avg accuracy: {stats['avg_accuracy_score']:.1f}%")
                        print(f"  Throughput: {stats['avg_tokens_per_second']:.1f} tok/s")
                    else:
                        print(f"\n🔹 {provider.upper()}: ❌ All tests failed")
            
            if 'summary' in report and 'best_overall' in report['summary']:
                print(f"\n🏆 Best overall provider: {report['summary']['best_overall']}")
            
            if 'summary' in report and 'recommendations' in report['summary']:
                print("\n💡 Recommendations:")
                for use_case, recommendation in report['summary']['recommendations'].items():
                    print(f"  {use_case}: {recommendation}")
            
            return report
            
        except Exception as e:
            logger.error(f"Benchmark failed: {e}")
            return {}
    
    async def test_different_complexities(self) -> bool:
        """Test responses for different query complexities"""
        if not self.llm_manager:
            logger.error("LLM Manager not initialized")
            return False
        
        logger.info("🎯 Testing different query complexities...")
        
        complexity_tests = [
            ("Hi", QueryComplexity.SIMPLE, "Simple greeting"),
            ("What are your business hours?", QueryComplexity.MEDIUM, "Medium inquiry"),
            ("Can you analyze my account and recommend the best service plan?", QueryComplexity.COMPLEX, "Complex analysis"),
            ("Compare all available options and explain why one is better than others.", QueryComplexity.REASONING, "Reasoning task")
        ]
        
        success_count = 0
        
        for query, complexity, description in complexity_tests:
            try:
                print(f"\n🔄 Testing {description}...")
                print(f"  Query: {query}")
                
                response = await self.llm_manager.generate_response(query, complexity=complexity)
                
                print(f"  ✅ Provider: {response.provider}")
                print(f"  ✅ Response length: {len(response.content)} chars")
                print(f"  ✅ Response time: {response.response_time:.2f}s")
                
                success_count += 1
                
            except Exception as e:
                print(f"  ❌ Failed: {e}")
        
        success_rate = (success_count / len(complexity_tests)) * 100
        print(f"\n📊 Complexity test results: {success_count}/{len(complexity_tests)} ({success_rate:.1f}%) passed")
        
        return success_count > 0
    
    def print_setup_instructions(self):
        """Print setup instructions for users"""
        print("\n" + "="*60)
        print("🚀 LLM INTEGRATION SETUP INSTRUCTIONS")
        print("="*60)
        
        enabled_providers = self.config.get_enabled_providers()
        
        if not enabled_providers:
            print("\n❌ No LLM providers are currently enabled!")
            print("\n📝 To get started:")
            print("1. Get API keys from one or more providers:")
            print("   • Groq (Recommended): https://console.groq.com/keys")
            print("   • OpenRouter: https://openrouter.ai/keys")
            print("   • Google AI: https://aistudio.google.com/app/apikey")
            print("   • HuggingFace: https://huggingface.co/settings/tokens")
            print("\n2. Set environment variables:")
            print("   $env:GROQ_API_KEY='your_api_key_here'  # PowerShell")
            print("   set GROQ_API_KEY=your_api_key_here     # Command Prompt")
            print("\n3. Or create a config file:")
            print("   python -c \"from core.llm_config import create_sample_config_file; create_sample_config_file()\"")
            print("\n4. Install dependencies:")
            print("   pip install -r requirements_llm.txt")
        else:
            print(f"\n✅ {len(enabled_providers)} provider(s) enabled and ready!")
            for provider in enabled_providers.keys():
                print(f"   • {provider}")
    
    async def run_full_test_suite(self):
        """Run the complete test suite"""
        print("\n" + "="*60)
        print("🧪 LLM INTEGRATION TEST SUITE")
        print("="*60)
        
        # Check configuration
        config_summary = self.check_configuration()
        
        # Print setup instructions if needed
        if config_summary['enabled_providers'] == 0:
            self.print_setup_instructions()
            return False
        
        # Setup LLM manager
        if not await self.setup():
            return False
        
        # Run tests
        test_results = {
            'basic_functionality': await self.test_basic_functionality(),
            'provider_fallback': await self.test_provider_fallback(),
            'complexity_handling': await self.test_different_complexities()
        }
        
        # Run benchmark if basic tests pass
        if any(test_results.values()):
            benchmark_report = await self.run_performance_benchmark()
            test_results['benchmark'] = bool(benchmark_report)
        
        # Print final results
        print("\n" + "="*60)
        print("📊 FINAL TEST RESULTS")
        print("="*60)
        
        passed_tests = sum(test_results.values())
        total_tests = len(test_results)
        
        for test_name, passed in test_results.items():
            status = "✅ PASSED" if passed else "❌ FAILED"
            print(f"  {test_name.replace('_', ' ').title()}: {status}")
        
        overall_status = "✅ SUCCESS" if passed_tests == total_tests else "⚠️ PARTIAL" if passed_tests > 0 else "❌ FAILED"
        print(f"\n🎯 Overall: {overall_status} ({passed_tests}/{total_tests} tests passed)")
        
        if passed_tests > 0:
            print("\n🚀 LLM integration is ready for use!")
        else:
            print("\n❌ LLM integration needs configuration. Check the setup instructions above.")
        
        return passed_tests > 0

async def main():
    """Main test function"""
    tester = LLMIntegrationTester()
    
    try:
        success = await tester.run_full_test_suite()
        return 0 if success else 1
    except KeyboardInterrupt:
        print("\n⚠️ Test interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Test suite failed: {e}")
        return 1

if __name__ == "__main__":
    # Handle command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--setup":
            print_setup_guide()
            create_sample_config_file()
            sys.exit(0)
        elif sys.argv[1] == "--config":
            config = LLMConfig()
            print(config.get_config_summary())
            sys.exit(0)
        elif sys.argv[1] == "--help":
            print("""
LLM Integration Test Script

Usage:
    python test_llm_integration.py           # Run full test suite
    python test_llm_integration.py --setup   # Show setup guide and create config
    python test_llm_integration.py --config  # Show current configuration
    python test_llm_integration.py --help    # Show this help

Environment Variables:
    GROQ_API_KEY         # Groq API key (recommended)
    OPENROUTER_API_KEY   # OpenRouter API key
    GOOGLE_AI_API_KEY    # Google AI API key
    HUGGINGFACE_API_KEY  # HuggingFace API key
    OLLAMA_ENABLED       # Enable local Ollama (true/false)

For detailed setup instructions, run with --setup flag.
""")
            sys.exit(0)
    
    # Run the test suite
    exit_code = asyncio.run(main())
    sys.exit(exit_code)