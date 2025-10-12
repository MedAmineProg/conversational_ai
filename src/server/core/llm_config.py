import os
from typing import Dict, Any, Optional
from dataclasses import dataclass
import json

@dataclass
class LLMProviderConfig:
    """Configuration for a single LLM provider"""
    api_key: str
    base_url: Optional[str] = None
    model: Optional[str] = None
    max_tokens: int = 1000
    temperature: float = 0.7
    timeout: int = 30
    rate_limit_per_minute: int = 60
    enabled: bool = True
    cost_per_1k_tokens: float = 0.0
    local_config: Optional[Dict[str, Any]] = None  # For local model configurations

class LLMConfig:
    """LLM Configuration Manager"""
    
    def __init__(self, config_file: str = "llm_config.json"):
        self.config_file = config_file
        self.providers = self._load_config()
    
    def _load_config(self) -> Dict[str, LLMProviderConfig]:
        """Load configuration from file or environment variables"""
        config = {}
        
        # Try to load from config file first
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    file_config = json.load(f)
                    for provider, settings in file_config.items():
                        # Handle local_config field separately
                        local_config = settings.pop('local_config', None)
                        provider_config = LLMProviderConfig(**settings)
                        provider_config.local_config = local_config
                        config[provider] = provider_config
            except Exception as e:
                print(f"Warning: Could not load config file {self.config_file}: {e}")
        
        # Load from environment variables (override file config)
        config.update(self._load_from_env())
        
        # Set default configurations if no config found
        if not config:
            config = self._get_default_config()
        
        return config
    
    def _load_from_env(self) -> Dict[str, LLMProviderConfig]:
        """Load configuration from environment variables"""
        config = {}
        
        # Groq configuration
        if os.getenv('GROQ_API_KEY'):
            config['groq'] = LLMProviderConfig(
                api_key=os.getenv('GROQ_API_KEY'),
                base_url="https://api.groq.com/openai/v1",
                model=os.getenv('GROQ_MODEL', 'llama-3.1-70b-versatile'),
                max_tokens=int(os.getenv('GROQ_MAX_TOKENS', '1000')),
                temperature=float(os.getenv('GROQ_TEMPERATURE', '0.7')),
                rate_limit_per_minute=int(os.getenv('GROQ_RATE_LIMIT', '30')),
                cost_per_1k_tokens=0.0  # Free tier
            )
        
        # OpenRouter configuration
        if os.getenv('OPENROUTER_API_KEY'):
            config['openrouter'] = LLMProviderConfig(
                api_key=os.getenv('OPENROUTER_API_KEY'),
                base_url="https://openrouter.ai/api/v1",
                model=os.getenv('OPENROUTER_MODEL', 'meta-llama/llama-3.1-8b-instruct:free'),
                max_tokens=int(os.getenv('OPENROUTER_MAX_TOKENS', '1000')),
                temperature=float(os.getenv('OPENROUTER_TEMPERATURE', '0.7')),
                rate_limit_per_minute=int(os.getenv('OPENROUTER_RATE_LIMIT', '20')),
                cost_per_1k_tokens=0.0  # Free models available
            )
        
        # Google AI configuration
        if os.getenv('GOOGLE_AI_API_KEY'):
            config['google'] = LLMProviderConfig(
                api_key=os.getenv('GOOGLE_AI_API_KEY'),
                base_url="https://generativelanguage.googleapis.com/v1beta",
                model=os.getenv('GOOGLE_AI_MODEL', 'gemini-1.5-flash'),
                max_tokens=int(os.getenv('GOOGLE_AI_MAX_TOKENS', '1000')),
                temperature=float(os.getenv('GOOGLE_AI_TEMPERATURE', '0.7')),
                rate_limit_per_minute=int(os.getenv('GOOGLE_AI_RATE_LIMIT', '15')),
                cost_per_1k_tokens=0.0  # Free tier available
            )
        
        # HuggingFace configuration
        if os.getenv('HUGGINGFACE_API_KEY'):
            config['huggingface'] = LLMProviderConfig(
                api_key=os.getenv('HUGGINGFACE_API_KEY'),
                base_url="https://api-inference.huggingface.co/models",
                model=os.getenv('HUGGINGFACE_MODEL', 'microsoft/DialoGPT-large'),
                max_tokens=int(os.getenv('HUGGINGFACE_MAX_TOKENS', '500')),
                temperature=float(os.getenv('HUGGINGFACE_TEMPERATURE', '0.7')),
                rate_limit_per_minute=int(os.getenv('HUGGINGFACE_RATE_LIMIT', '10')),
                cost_per_1k_tokens=0.0  # Free tier
            )
        
        # Ollama configuration (local)
        if os.getenv('OLLAMA_ENABLED', 'false').lower() == 'true':
            config['ollama'] = LLMProviderConfig(
                api_key="local",  # No API key needed for local
                base_url=os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434'),
                model=os.getenv('OLLAMA_MODEL', 'llama3.1:8b'),
                max_tokens=int(os.getenv('OLLAMA_MAX_TOKENS', '1000')),
                temperature=float(os.getenv('OLLAMA_TEMPERATURE', '0.7')),
                rate_limit_per_minute=int(os.getenv('OLLAMA_RATE_LIMIT', '100')),
                cost_per_1k_tokens=0.0  # Local, no cost
            )
        
        return config
    
    def _get_default_config(self) -> Dict[str, LLMProviderConfig]:
        """Get default configuration (demo mode)"""
        return {
            'demo': LLMProviderConfig(
                api_key="demo_key",
                base_url="demo",
                model="demo_model",
                max_tokens=500,
                temperature=0.7,
                enabled=False,  # Disabled by default
                cost_per_1k_tokens=0.0
            )
        }
    
    def save_config(self):
        """Save current configuration to file"""
        config_dict = {}
        for provider, config in self.providers.items():
            provider_dict = {
                'api_key': config.api_key,
                'base_url': config.base_url,
                'model': config.model,
                'max_tokens': config.max_tokens,
                'temperature': config.temperature,
                'timeout': config.timeout,
                'rate_limit_per_minute': config.rate_limit_per_minute,
                'enabled': config.enabled,
                'cost_per_1k_tokens': config.cost_per_1k_tokens
            }
            # Add local_config if present
            if config.local_config is not None:
                provider_dict['local_config'] = config.local_config
            config_dict[provider] = provider_dict
        
        with open(self.config_file, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    def get_provider_config(self, provider_name: str) -> Optional[LLMProviderConfig]:
        """Get configuration for a specific provider"""
        return self.providers.get(provider_name)
    
    def add_provider(self, provider_name: str, config: LLMProviderConfig):
        """Add or update a provider configuration"""
        self.providers[provider_name] = config
    
    def remove_provider(self, provider_name: str):
        """Remove a provider configuration"""
        if provider_name in self.providers:
            del self.providers[provider_name]
    
    def enable_provider(self, provider_name: str):
        """Enable a provider"""
        if provider_name in self.providers:
            self.providers[provider_name].enabled = True
    
    def disable_provider(self, provider_name: str):
        """Disable a provider"""
        if provider_name in self.providers:
            self.providers[provider_name].enabled = False
    
    def get_enabled_providers(self) -> Dict[str, LLMProviderConfig]:
        """Get only enabled providers"""
        return {name: config for name, config in self.providers.items() if config.enabled}
    
    def validate_config(self) -> Dict[str, bool]:
        """Validate all provider configurations"""
        validation_results = {}
        
        for provider_name, config in self.providers.items():
            is_valid = True
            
            # Check required fields
            if not config.api_key and provider_name != 'ollama':
                is_valid = False
            
            if not config.model:
                is_valid = False
            
            if config.max_tokens <= 0:
                is_valid = False
            
            if not (0 <= config.temperature <= 2):
                is_valid = False
            
            validation_results[provider_name] = is_valid
        
        return validation_results
    
    def get_config_summary(self) -> Dict[str, Any]:
        """Get a summary of current configuration"""
        enabled_count = len(self.get_enabled_providers())
        total_count = len(self.providers)
        
        validation_results = self.validate_config()
        valid_count = sum(validation_results.values())
        
        return {
            'total_providers': total_count,
            'enabled_providers': enabled_count,
            'valid_providers': valid_count,
            'provider_list': list(self.providers.keys()),
            'enabled_list': list(self.get_enabled_providers().keys()),
            'validation_results': validation_results
        }

# Environment variable setup guide
ENV_SETUP_GUIDE = """
# LLM Provider Environment Variables Setup Guide

## Groq (Recommended - Fast and Free)
# Get API key from: https://console.groq.com/keys
export GROQ_API_KEY="your_groq_api_key_here"
export GROQ_MODEL="llama-3.1-70b-versatile"  # or llama-3.1-8b-instant for faster responses

## OpenRouter (Many Models Available)
# Get API key from: https://openrouter.ai/keys
export OPENROUTER_API_KEY="your_openrouter_api_key_here"
export OPENROUTER_MODEL="meta-llama/llama-3.1-8b-instruct:free"  # Free model

## Google AI Studio (Gemini Models)
# Get API key from: https://aistudio.google.com/app/apikey
export GOOGLE_AI_API_KEY="your_google_ai_api_key_here"
export GOOGLE_AI_MODEL="gemini-1.5-flash"

## HuggingFace (Open Source Models)
# Get API key from: https://huggingface.co/settings/tokens
export HUGGINGFACE_API_KEY="your_huggingface_api_key_here"
export HUGGINGFACE_MODEL="microsoft/DialoGPT-large"

## Ollama (Local LLMs - Optional)
# Install Ollama from: https://ollama.ai/
# Then run: ollama pull llama3.1:8b
export OLLAMA_ENABLED="true"
export OLLAMA_BASE_URL="http://localhost:11434"
export OLLAMA_MODEL="llama3.1:8b"

## Usage in PowerShell (Windows)
$env:GROQ_API_KEY="your_groq_api_key_here"
$env:GROQ_MODEL="llama-3.1-70b-versatile"

## Usage in Command Prompt (Windows)
set GROQ_API_KEY=your_groq_api_key_here
set GROQ_MODEL=llama-3.1-70b-versatile
"""

def print_setup_guide():
    """Print the environment setup guide"""
    print(ENV_SETUP_GUIDE)

def create_sample_config_file(filename: str = "llm_config.json"):
    """Create a sample configuration file"""
    sample_config = {
        "groq": {
            "api_key": "your_groq_api_key_here",
            "base_url": "https://api.groq.com/openai/v1",
            "model": "llama-3.1-70b-versatile",
            "max_tokens": 1000,
            "temperature": 0.7,
            "timeout": 30,
            "rate_limit_per_minute": 30,
            "enabled": false,
            "cost_per_1k_tokens": 0.0
        },
        "openrouter": {
            "api_key": "your_openrouter_api_key_here",
            "base_url": "https://openrouter.ai/api/v1",
            "model": "meta-llama/llama-3.1-8b-instruct:free",
            "max_tokens": 1000,
            "temperature": 0.7,
            "timeout": 30,
            "rate_limit_per_minute": 20,
            "enabled": false,
            "cost_per_1k_tokens": 0.0
        },
        "google": {
            "api_key": "your_google_ai_api_key_here",
            "base_url": "https://generativelanguage.googleapis.com/v1beta",
            "model": "gemini-1.5-flash",
            "max_tokens": 1000,
            "temperature": 0.7,
            "timeout": 30,
            "rate_limit_per_minute": 15,
            "enabled": false,
            "cost_per_1k_tokens": 0.0
        }
    }
    
    with open(filename, 'w') as f:
        json.dump(sample_config, f, indent=2)
    
    print(f"Sample configuration file created: {filename}")
    print("Please update the API keys and set 'enabled': true for providers you want to use.")

if __name__ == "__main__":
    # Create sample config and print setup guide
    create_sample_config_file()
    print_setup_guide()