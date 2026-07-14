import asyncio
import time
import json
import logging
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum
import aiohttp
import requests
from datetime import datetime, timedelta

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryComplexity(Enum):
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"
    REASONING = "reasoning"

class ProviderStatus(Enum):
    ACTIVE = "active"
    RATE_LIMITED = "rate_limited"
    ERROR = "error"
    OFFLINE = "offline"

@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    response_time: float
    tokens_used: int
    cost: float = 0.0
    metadata: Dict[str, Any] = None

@dataclass
class ProviderConfig:
    name: str
    api_key: Optional[str]
    base_url: str
    models: List[str]
    rate_limits: Dict[str, int]
    cost_per_token: Dict[str, float]
    status: ProviderStatus = ProviderStatus.ACTIVE
    last_error: Optional[str] = None
    error_count: int = 0

class BaseProvider:
    """Base class for all LLM providers"""
    
    def __init__(self, config: ProviderConfig):
        self.config = config
        self.request_count = 0
        self.last_request_time = None
        self.rate_limit_reset = None
    
    async def generate(self, prompt: str, model: str = None, **kwargs) -> LLMResponse:
        """Generate response from LLM"""
        raise NotImplementedError
    
    def check_rate_limit(self) -> bool:
        """Check if we're within rate limits"""
        if self.rate_limit_reset and datetime.now() < self.rate_limit_reset:
            return False
        return True
    
    def update_status(self, status: ProviderStatus, error: str = None):
        """Update provider status"""
        self.config.status = status
        if error:
            self.config.last_error = error
            self.config.error_count += 1

class GroqProvider(BaseProvider):
    """Groq LLM Provider - Ultra-fast inference"""
    
    def __init__(self, api_key: str = None):
        config = ProviderConfig(
            name="groq",
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            # Current Groq production models (the older llama3-*-8192 / mixtral
            # models were decommissioned and now 400).
            models=["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
            rate_limits={"requests_per_minute": 30, "tokens_per_minute": 6000},
            cost_per_token={"input": 0.0, "output": 0.0}  # Currently free
        )
        super().__init__(config)

    async def generate(self, prompt: str, model: str = "llama-3.3-70b-versatile", **kwargs) -> LLMResponse:
        if not self.check_rate_limit():
            raise Exception("Rate limit exceeded")
        
        start_time = time.time()
        
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 1000)
        }

        max_attempts = 4
        try:
            async with aiohttp.ClientSession() as session:
                for attempt in range(max_attempts):
                    async with session.post(
                        f"{self.config.base_url}/chat/completions",
                        headers=headers,
                        json=payload
                    ) as response:
                        if response.status == 200:
                            data = await response.json()
                            content = data["choices"][0]["message"]["content"]
                            tokens_used = data["usage"]["total_tokens"]
                            self.update_status(ProviderStatus.ACTIVE)
                            return LLMResponse(
                                content=content,
                                provider="groq",
                                model=model,
                                response_time=time.time() - start_time,
                                tokens_used=tokens_used,
                                cost=0.0
                            )
                        # Rate limit (429): retry with backoff, and mark the
                        # provider RATE_LIMITED (transient) rather than ERROR, so
                        # the manager keeps trying it on later calls instead of
                        # permanently disabling it after one throttle.
                        if response.status == 429:
                            self.update_status(ProviderStatus.RATE_LIMITED, "429")
                            if attempt < max_attempts - 1:
                                retry_after = response.headers.get("retry-after")
                                delay = float(retry_after) if retry_after else 2.0 * (2 ** attempt)
                                await asyncio.sleep(min(delay, 30.0))
                                continue
                            raise Exception("Groq API error: 429")
                        error_msg = f"Groq API error: {response.status}"
                        self.update_status(ProviderStatus.ERROR, error_msg)
                        raise Exception(error_msg)
        except Exception as e:
            # Preserve a RATE_LIMITED status (retriable); only hard-fail otherwise.
            if self.config.status != ProviderStatus.RATE_LIMITED:
                self.update_status(ProviderStatus.ERROR, str(e))
            raise e

class OpenRouterProvider(BaseProvider):
    """OpenRouter Provider - Access to 300+ models"""
    
    def __init__(self, api_key: str = None, provider_config: dict = None):
        # Load model from configuration if provided
        model = "meta-llama/llama-3.1-8b-instruct:free"  # Default fallback
        base_url = "https://openrouter.ai/api/v1"
        
        if provider_config:
            model = provider_config.get('model', model)
            base_url = provider_config.get('base_url', base_url)
        
        config = ProviderConfig(
            name="openrouter",
            api_key=api_key,
            base_url=base_url,
            models=[
                model,  # Use configured model as primary
                "meta-llama/llama-3.1-8b-instruct:free",
                "meta-llama/llama-3.1-70b-instruct:free",
                "google/gemma-2-9b-it:free",
                "mistralai/mistral-7b-instruct:free",
                "openrouter/horizon-beta"
            ],
            rate_limits={"requests_per_minute": 20, "requests_per_day": 50},
            cost_per_token={"input": 0.0, "output": 0.0}  # Free tier
        )
        super().__init__(config)
        self.default_model = model  # Store configured model
    
    async def generate(self, prompt: str, model: str = None, **kwargs) -> LLMResponse:
        # Use configured model if no model specified
        if model is None:
            model = self.default_model
        if not self.check_rate_limit():
            raise Exception("Rate limit exceeded")
        
        start_time = time.time()
        
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://call-assistant.local",
            "X-Title": "Call Assistant"
        }
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 1000)
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.config.base_url}/chat/completions",
                    headers=headers,
                    json=payload
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        content = data["choices"][0]["message"]["content"]
                        tokens_used = data.get("usage", {}).get("total_tokens", 0)
                        
                        self.update_status(ProviderStatus.ACTIVE)
                        
                        return LLMResponse(
                            content=content,
                            provider="openrouter",
                            model=model,
                            response_time=time.time() - start_time,
                            tokens_used=tokens_used,
                            cost=0.0
                        )
                    else:
                        error_msg = f"OpenRouter API error: {response.status}"
                        self.update_status(ProviderStatus.ERROR, error_msg)
                        raise Exception(error_msg)
        
        except Exception as e:
            self.update_status(ProviderStatus.ERROR, str(e))
            raise e

class GoogleAIProvider(BaseProvider):
    """Google AI Studio Provider - Gemini models"""
    
    def __init__(self, api_key: str = None):
        config = ProviderConfig(
            name="google",
            api_key=api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta",
            models=["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp"],
            rate_limits={"requests_per_minute": 15, "tokens_per_minute": 250000},
            cost_per_token={"input": 0.0, "output": 0.0}  # Free tier
        )
        super().__init__(config)
    
    async def generate(self, prompt: str, model: str = "gemini-1.5-flash", **kwargs) -> LLMResponse:
        if not self.check_rate_limit():
            raise Exception("Rate limit exceeded")
        
        start_time = time.time()
        
        url = f"{self.config.base_url}/models/{model}:generateContent?key={self.config.api_key}"
        
        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "temperature": kwargs.get("temperature", 0.7),
                "maxOutputTokens": kwargs.get("max_tokens", 1000)
            }
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload) as response:
                    if response.status == 200:
                        data = await response.json()
                        content = data["candidates"][0]["content"]["parts"][0]["text"]
                        tokens_used = data.get("usageMetadata", {}).get("totalTokenCount", 0)
                        
                        self.update_status(ProviderStatus.ACTIVE)
                        
                        return LLMResponse(
                            content=content,
                            provider="google",
                            model=model,
                            response_time=time.time() - start_time,
                            tokens_used=tokens_used,
                            cost=0.0
                        )
                    else:
                        error_msg = f"Google AI API error: {response.status}"
                        self.update_status(ProviderStatus.ERROR, error_msg)
                        raise Exception(error_msg)
        
        except Exception as e:
            self.update_status(ProviderStatus.ERROR, str(e))
            raise e

class HuggingFaceProvider(BaseProvider):
    """HuggingFace Inference API Provider"""
    
    def __init__(self, api_key: str = None):
        config = ProviderConfig(
            name="huggingface",
            api_key=api_key,
            base_url="https://api-inference.huggingface.co",
            models=[
                "microsoft/DialoGPT-large",
                "facebook/blenderbot-400M-distill",
                "microsoft/DialoGPT-medium"
            ],
            rate_limits={"requests_per_hour": 1000},
            cost_per_token={"input": 0.0, "output": 0.0}  # Free tier with credits
        )
        super().__init__(config)
    
    async def generate(self, prompt: str, model: str = "microsoft/DialoGPT-large", **kwargs) -> LLMResponse:
        if not self.check_rate_limit():
            raise Exception("Rate limit exceeded")
        
        start_time = time.time()
        
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "temperature": kwargs.get("temperature", 0.7),
                "max_new_tokens": kwargs.get("max_tokens", 1000)
            }
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.config.base_url}/models/{model}",
                    headers=headers,
                    json=payload
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        content = data[0]["generated_text"] if isinstance(data, list) else data["generated_text"]
                        
                        self.update_status(ProviderStatus.ACTIVE)
                        
                        return LLMResponse(
                            content=content,
                            provider="huggingface",
                            model=model,
                            response_time=time.time() - start_time,
                            tokens_used=len(content.split()),  # Approximate
                            cost=0.0
                        )
                    else:
                        error_msg = f"HuggingFace API error: {response.status}"
                        self.update_status(ProviderStatus.ERROR, error_msg)
                        raise Exception(error_msg)
        
        except Exception as e:
            self.update_status(ProviderStatus.ERROR, str(e))
            raise e

class OllamaProvider(BaseProvider):
    """Local Ollama Provider - Privacy-focused local inference"""
    
    def __init__(self, base_url: str = "http://localhost:11434"):
        config = ProviderConfig(
            name="ollama",
            api_key=None,
            base_url=base_url,
            models=["llama3.1", "llama3.2", "gemma2", "mistral", "deepseek-r1"],
            rate_limits={},  # No rate limits for local
            cost_per_token={"input": 0.0, "output": 0.0}  # Free local inference
        )
        super().__init__(config)
    
    async def generate(self, prompt: str, model: str = "llama3.1", **kwargs) -> LLMResponse:
        start_time = time.time()
        
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.7),
                "num_predict": kwargs.get("max_tokens", 1000)
            }
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.config.base_url}/api/generate",
                    json=payload
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        content = data["response"]
                        
                        self.update_status(ProviderStatus.ACTIVE)
                        
                        return LLMResponse(
                            content=content,
                            provider="ollama",
                            model=model,
                            response_time=time.time() - start_time,
                            tokens_used=len(content.split()),  # Approximate
                            cost=0.0
                        )
                    else:
                        error_msg = f"Ollama API error: {response.status}"
                        self.update_status(ProviderStatus.ERROR, error_msg)
                        raise Exception(error_msg)
        
        except Exception as e:
            self.update_status(ProviderStatus.ERROR, str(e))
            raise e

class LocalLLMProvider(BaseProvider):
    """Local LLM Provider using transformers library"""
    
    def __init__(self, config_dict: dict = None):
        from .local_llm_manager import local_llm_manager
        
        # Extract local config
        local_config = config_dict.get('local_config', {}) if config_dict else {}
        model_name = config_dict.get('model', 'llama-3.2-3b') if config_dict else 'llama-3.2-3b'
        
        config = ProviderConfig(
            name="local_llm",
            api_key="local",  # No API key needed for local
            base_url="local",
            models=list(local_config.get('available_models', {}).keys()) or ["llama-3.2-3b", "phi-3-mini", "gemma-2b", "qwen2.5-3b"],
            rate_limits={"requests_per_minute": 10, "requests_per_day": 100},  # Conservative limits for local
            cost_per_token={"input": 0.0, "output": 0.0}  # No cost for local
        )
        super().__init__(config)
        
        self.local_manager = local_llm_manager
        self.current_model = model_name
        self.local_config = local_config
        
        # Update local manager configuration if provided
        if local_config:
            if 'max_vram_mb' in local_config:
                self.local_manager.max_vram_mb = local_config['max_vram_mb']
    
    async def generate(self, prompt: str, model: str = None, **kwargs) -> LLMResponse:
        if not self.check_rate_limit():
            raise Exception("Rate limit exceeded")
        
        # Use current model if none specified
        if model is None:
            model = self.current_model
        
        try:
            # Generate response using local LLM manager
            local_response = await self.local_manager.generate_response(
                prompt=prompt,
                model_name=model,
                max_tokens=kwargs.get("max_tokens", 512),
                temperature=kwargs.get("temperature", 0.7)
            )
            
            self.update_status(ProviderStatus.ACTIVE)
            
            return LLMResponse(
                content=local_response.content,
                provider="local_llm",
                model=local_response.model,
                response_time=local_response.response_time,
                tokens_used=local_response.tokens_used,
                cost=0.0,  # No cost for local
                metadata={
                    "memory_used_mb": local_response.memory_used_mb,
                    "gpu_memory_used_mb": local_response.gpu_memory_used_mb,
                    "device": local_response.metadata.get("device", "unknown"),
                    "quantization": local_response.metadata.get("quantization", "unknown")
                }
            )
            
        except Exception as e:
            error_msg = f"Local LLM error: {str(e)}"
            self.update_status(ProviderStatus.ERROR, error_msg)
            raise Exception(error_msg)
    
    def get_available_models(self) -> List[str]:
        """Get list of available local models"""
        return self.local_manager.get_available_models()
    
    def get_model_status(self) -> Dict[str, Any]:
        """Get status of local models"""
        return self.local_manager.get_model_status()
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        return self.local_manager.get_performance_stats()

class CloudLLMManager:
    """Main LLM Manager for routing and managing multiple providers"""
    
    def __init__(self):
        self.providers: Dict[str, BaseProvider] = {}
        self.routing_strategy = {
            QueryComplexity.SIMPLE: ["local_llm", "groq", "ollama", "openrouter"],
            QueryComplexity.MEDIUM: ["google", "local_llm", "openrouter", "groq"],
            QueryComplexity.COMPLEX: ["openrouter", "google", "local_llm", "huggingface"],
            QueryComplexity.REASONING: ["openrouter", "local_llm", "ollama", "google"]
        }
        self.fallback_order = ["local_llm", "ollama", "groq", "openrouter", "google", "huggingface"]
        
        # Auto-initialize providers from configuration
        self._load_providers_from_config()
    
    def _load_providers_from_config(self):
        """Load providers from LLM configuration file"""
        try:
            from .llm_config import LLMConfig
            import os
            
            # Try to find the config file in the correct location
            config_path = None
            possible_paths = [
                'llm_config.json',
                'server/llm_config.json',
                os.path.join(os.path.dirname(__file__), '..', 'llm_config.json')
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    config_path = path
                    break
            
            if config_path:
                config = LLMConfig(config_path)
            else:
                config = LLMConfig()  # Fallback to default
                
            enabled_providers = config.get_enabled_providers()
            
            for provider_name, provider_config in enabled_providers.items():
                api_key = provider_config.api_key
                
                if provider_name == 'groq' and api_key:
                    provider = GroqProvider(api_key)
                    self.add_provider(provider)
                elif provider_name == 'openrouter' and api_key:
                    # Pass the full provider config to OpenRouterProvider
                    provider_dict = {
                        'model': provider_config.model,
                        'base_url': provider_config.base_url
                    }
                    provider = OpenRouterProvider(api_key, provider_dict)
                    self.add_provider(provider)
                elif provider_name == 'google_ai' and api_key:
                    provider = GoogleAIProvider(api_key)
                    self.add_provider(provider)
                elif provider_name == 'huggingface' and api_key:
                    provider = HuggingFaceProvider(api_key)
                    self.add_provider(provider)
                elif provider_name == 'ollama':
                    # Ollama doesn't need API key
                    try:
                        provider = OllamaProvider()
                        self.add_provider(provider)
                    except Exception as e:
                        logger.warning(f"Ollama not available: {e}")
                elif provider_name == 'local_llm':
                    # Local LLM provider
                    try:
                        provider_dict = {
                            'model': provider_config.model,
                            'local_config': provider_config.local_config
                        }
                        provider = LocalLLMProvider(provider_dict)
                        self.add_provider(provider)
                        logger.info(f"Local LLM provider initialized with model: {provider_config.model}")
                    except Exception as e:
                        logger.warning(f"Local LLM not available: {e}")
            
            logger.info(f"Loaded {len(self.providers)} providers from configuration")
            
        except Exception as e:
            logger.warning(f"Failed to load providers from configuration: {e}")
        
    def add_provider(self, provider: BaseProvider):
        """Add a provider to the manager"""
        self.providers[provider.config.name] = provider
        logger.info(f"Added provider: {provider.config.name}")
    
    def get_complexity(self, prompt: str) -> QueryComplexity:
        """Determine query complexity based on prompt analysis"""
        prompt_lower = prompt.lower()
        
        # Reasoning indicators
        reasoning_keywords = ["explain", "analyze", "compare", "evaluate", "reason", "think", "solve", "calculate"]
        if any(keyword in prompt_lower for keyword in reasoning_keywords):
            return QueryComplexity.REASONING
        
        # Complex indicators
        complex_keywords = ["detailed", "comprehensive", "elaborate", "multiple", "various"]
        if any(keyword in prompt_lower for keyword in complex_keywords) or len(prompt) > 200:
            return QueryComplexity.COMPLEX
        
        # Simple indicators
        simple_keywords = ["what", "who", "when", "where", "yes", "no", "hello", "hi"]
        if any(keyword in prompt_lower for keyword in simple_keywords) and len(prompt) < 50:
            return QueryComplexity.SIMPLE
        
        return QueryComplexity.MEDIUM
    
    async def generate_response(self, prompt: str, complexity: QueryComplexity = None, preferred_provider: str = None, max_tokens: int = None) -> LLMResponse:
        """Generate response using the best available provider"""
        if complexity is None:
            complexity = self.get_complexity(prompt)
        gen_kwargs = {} if max_tokens is None else {"max_tokens": max_tokens}
        
        # Get provider priority list
        if preferred_provider and preferred_provider in self.providers:
            provider_order = [preferred_provider]
        else:
            provider_order = self.routing_strategy.get(complexity, self.fallback_order)
        
        # Try providers in order
        last_error = None
        for provider_name in provider_order:
            if provider_name not in self.providers:
                continue
                
            provider = self.providers[provider_name]
            
            # Skip if provider is in error state
            if provider.config.status == ProviderStatus.ERROR:
                continue
            
            try:
                logger.info(f"Attempting generation with {provider_name}")
                response = await provider.generate(prompt, **gen_kwargs)
                logger.info(f"Successfully generated response with {provider_name}")
                return response
                
            except Exception as e:
                last_error = e
                logger.warning(f"Provider {provider_name} failed: {str(e)}")
                continue
        
        # If all providers failed
        raise Exception(f"All providers failed. Last error: {last_error}")
    
    def get_provider_status(self) -> Dict[str, Dict[str, Any]]:
        """Get status of all providers"""
        status = {}
        for name, provider in self.providers.items():
            status[name] = {
                "status": provider.config.status.value,
                "models": provider.config.models,
                "rate_limits": provider.config.rate_limits,
                "error_count": provider.config.error_count,
                "last_error": provider.config.last_error
            }
        return status

# Initialize the global LLM manager
llm_manager = CloudLLMManager()

# Function to initialize providers (call this during app startup)
def initialize_llm_providers(config: Dict[str, str] = None):
    """Initialize all LLM providers with API keys"""
    if config is None:
        config = {}
    
    # Add Groq provider
    if config.get("groq_api_key"):
        groq_provider = GroqProvider(config["groq_api_key"])
        llm_manager.add_provider(groq_provider)
    
    # Add OpenRouter provider
    if config.get("openrouter_api_key"):
        openrouter_provider = OpenRouterProvider(config["openrouter_api_key"])
        llm_manager.add_provider(openrouter_provider)
    
    # Add Google AI provider
    if config.get("google_api_key"):
        google_provider = GoogleAIProvider(config["google_api_key"])
        llm_manager.add_provider(google_provider)
    
    # Add HuggingFace provider
    if config.get("huggingface_api_key"):
        hf_provider = HuggingFaceProvider(config["huggingface_api_key"])
        llm_manager.add_provider(hf_provider)
    
    # Add Ollama provider (always available if running locally)
    try:
        ollama_provider = OllamaProvider()
        llm_manager.add_provider(ollama_provider)
    except Exception as e:
        logger.warning(f"Ollama not available: {e}")
    
    logger.info(f"Initialized {len(llm_manager.providers)} LLM providers")
    return llm_manager