#!/usr/bin/env python3
"""
LLM Integration Setup Script for Call Assistant

This script helps you:
1. Install required LLM dependencies
2. Configure API keys for various LLM providers
3. Test the LLM integration
4. Set up environment variables

Usage:
    python setup_llm.py --install     # Install dependencies
    python setup_llm.py --configure   # Configure API keys
    python setup_llm.py --test        # Test integration
    python setup_llm.py --all         # Do everything
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any

# Color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_colored(text: str, color: str = Colors.END):
    """Print colored text to terminal"""
    print(f"{color}{text}{Colors.END}")

def print_header(text: str):
    """Print a formatted header"""
    print("\n" + "="*60)
    print_colored(f"  {text}", Colors.BOLD + Colors.BLUE)
    print("="*60)

def install_dependencies():
    """Install LLM dependencies"""
    print_header("INSTALLING LLM DEPENDENCIES")
    
    requirements_file = Path(__file__).parent / "requirements_llm.txt"
    
    if not requirements_file.exists():
        print_colored("❌ requirements_llm.txt not found!", Colors.RED)
        return False
    
    try:
        print_colored("📦 Installing LLM dependencies...", Colors.YELLOW)
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", str(requirements_file)
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print_colored("✅ Dependencies installed successfully!", Colors.GREEN)
            return True
        else:
            print_colored(f"❌ Installation failed: {result.stderr}", Colors.RED)
            return False
            
    except Exception as e:
        print_colored(f"❌ Installation error: {e}", Colors.RED)
        return False

def configure_api_keys():
    """Interactive API key configuration"""
    print_header("CONFIGURING LLM API KEYS")
    
    config_file = Path(__file__).parent / "llm_config.json"
    
    if not config_file.exists():
        print_colored("❌ llm_config.json not found!", Colors.RED)
        return False
    
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        print_colored("\n🔑 Let's configure your LLM API keys...", Colors.BLUE)
        print_colored("(Press Enter to skip a provider)\n", Colors.YELLOW)
        
        providers_info = {
            "groq": {
                "name": "Groq (Recommended - Fast & Free)",
                "signup": "https://console.groq.com/",
                "description": "Ultra-fast inference, great free tier"
            },
            "openrouter": {
                "name": "OpenRouter (Many Models)",
                "signup": "https://openrouter.ai/",
                "description": "Access to 300+ models, some free"
            },
            "google_ai": {
                "name": "Google AI Studio",
                "signup": "https://aistudio.google.com/",
                "description": "Gemini models, generous free tier"
            },
            "huggingface": {
                "name": "Hugging Face",
                "signup": "https://huggingface.co/settings/tokens",
                "description": "Open-source models, free inference"
            },
            "ollama": {
                "name": "Ollama (Local)",
                "signup": "https://ollama.ai/",
                "description": "Run models locally, no API key needed"
            }
        }
        
        updated = False
        
        for provider_id, provider_config in config.items():
            if provider_id in providers_info:
                info = providers_info[provider_id]
                
                print_colored(f"\n🔧 {info['name']}", Colors.BOLD)
                print_colored(f"   {info['description']}", Colors.YELLOW)
                print_colored(f"   Sign up: {info['signup']}", Colors.BLUE)
                
                if provider_id == "ollama":
                    enable = input("   Enable Ollama? (y/N): ").strip().lower()
                    if enable in ['y', 'yes']:
                        config[provider_id]["enabled"] = True
                        updated = True
                        print_colored("   ✅ Ollama enabled (no API key needed)", Colors.GREEN)
                else:
                    current_key = provider_config.get("api_key", "")
                    if current_key:
                        print_colored(f"   Current key: {current_key[:10]}...", Colors.YELLOW)
                    
                    api_key = input("   Enter API key (or press Enter to skip): ").strip()
                    
                    if api_key:
                        config[provider_id]["api_key"] = api_key
                        config[provider_id]["enabled"] = True
                        updated = True
                        print_colored("   ✅ API key saved and provider enabled", Colors.GREEN)
                    elif current_key:
                        print_colored("   ⏭️ Keeping existing configuration", Colors.YELLOW)
                    else:
                        print_colored("   ⏭️ Skipped", Colors.YELLOW)
        
        if updated:
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
            print_colored("\n✅ Configuration saved!", Colors.GREEN)
        else:
            print_colored("\n⏭️ No changes made", Colors.YELLOW)
        
        return True
        
    except Exception as e:
        print_colored(f"❌ Configuration error: {e}", Colors.RED)
        return False

def test_integration():
    """Test LLM integration"""
    print_header("TESTING LLM INTEGRATION")
    
    try:
        print_colored("🧪 Running LLM integration tests...", Colors.YELLOW)
        
        # Import and run the test
        test_file = Path(__file__).parent / "test_llm_integration.py"
        
        if test_file.exists():
            result = subprocess.run([
                sys.executable, str(test_file), "--quick"
            ], capture_output=True, text=True, encoding='utf-8', errors='replace')
            
            if result.returncode == 0:
                print_colored("✅ LLM integration tests passed!", Colors.GREEN)
                print(result.stdout)
                return True
            else:
                print_colored("❌ Tests failed:", Colors.RED)
                print(result.stderr)
                return False
        else:
            print_colored("❌ Test file not found!", Colors.RED)
            return False
            
    except Exception as e:
        print_colored(f"❌ Test error: {e}", Colors.RED)
        return False

def create_env_file():
    """Create .env file with LLM configuration"""
    print_header("CREATING ENVIRONMENT FILE")
    
    env_file = Path(__file__).parent / ".env"
    config_file = Path(__file__).parent / "llm_config.json"
    
    if not config_file.exists():
        print_colored("❌ llm_config.json not found!", Colors.RED)
        return False
    
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        env_content = ["# LLM Configuration for Call Assistant\n"]
        
        for provider_id, provider_config in config["providers"].items():
            if provider_config.get("enabled") and provider_config.get("api_key"):
                env_key = f"{provider_id.upper()}_API_KEY"
                env_content.append(f"{env_key}={provider_config['api_key']}\n")
        
        if len(env_content) > 1:
            with open(env_file, 'w') as f:
                f.writelines(env_content)
            print_colored(f"✅ Environment file created: {env_file}", Colors.GREEN)
        else:
            print_colored("⏭️ No API keys to save to .env file", Colors.YELLOW)
        
        return True
        
    except Exception as e:
        print_colored(f"❌ Environment file error: {e}", Colors.RED)
        return False

def main():
    """Main setup function"""
    parser = argparse.ArgumentParser(
        description="Setup LLM integration for Call Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup_llm.py --all          # Complete setup
  python setup_llm.py --install      # Install dependencies only
  python setup_llm.py --configure    # Configure API keys only
  python setup_llm.py --test         # Test integration only
        """
    )
    
    parser.add_argument("--install", action="store_true", help="Install LLM dependencies")
    parser.add_argument("--configure", action="store_true", help="Configure API keys")
    parser.add_argument("--test", action="store_true", help="Test LLM integration")
    parser.add_argument("--env", action="store_true", help="Create .env file")
    parser.add_argument("--all", action="store_true", help="Run all setup steps")
    
    args = parser.parse_args()
    
    if not any([args.install, args.configure, args.test, args.env, args.all]):
        parser.print_help()
        return
    
    print_colored("🚀 Call Assistant LLM Setup", Colors.BOLD + Colors.BLUE)
    print_colored("This will help you set up LLM integration for enhanced responses\n", Colors.YELLOW)
    
    success = True
    
    if args.all or args.install:
        success &= install_dependencies()
    
    if args.all or args.configure:
        success &= configure_api_keys()
    
    if args.all or args.env:
        success &= create_env_file()
    
    if args.all or args.test:
        success &= test_integration()
    
    print_header("SETUP COMPLETE")
    
    if success:
        print_colored("🎉 LLM integration setup completed successfully!", Colors.GREEN)
        print_colored("\n📋 Next steps:", Colors.BLUE)
        print_colored("   1. Start your Call Assistant server", Colors.YELLOW)
        print_colored("   2. The system will automatically use LLM-enhanced responses", Colors.YELLOW)
        print_colored("   3. Monitor the logs for LLM performance", Colors.YELLOW)
    else:
        print_colored("⚠️ Setup completed with some issues. Check the logs above.", Colors.YELLOW)

if __name__ == "__main__":
    main()