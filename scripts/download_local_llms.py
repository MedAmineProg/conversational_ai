#!/usr/bin/env python3
"""
Local LLM Download Script

This script downloads local LLMs in parallel for background processing.
Supports: Llama 3.2 3B, Phi-3 Mini, Gemma 2B, Qwen2.5 3B

Usage:
    python download_local_llms.py
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

try:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
except ImportError as e:
    print(f"❌ Missing required packages: {e}")
    print("Please install with: pip install transformers torch huggingface-hub")
    sys.exit(1)

# Model configurations
MODELS = {
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "phi-3-mini": "microsoft/Phi-3-mini-4k-instruct", 
    "gemma-2b": "google/gemma-2b-it",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct"
}

def download_model(model_info):
    """
    Download a single model using huggingface_hub
    """
    model_id, model_name = model_info
    
    print(f"🔄 Starting download: {model_name}")
    print(f"   Model ID: {model_id}")
    
    try:
        start_time = time.time()
        
        # Download model files
        print(f"   📁 Downloading model files...")
        snapshot_download(
            repo_id=model_id,
            local_files_only=False
        )
        
        # Load tokenizer to ensure it's cached
        print(f"   🔤 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        elapsed = time.time() - start_time
        print(f"✅ {model_name}: Downloaded successfully in {elapsed:.1f}s")
        return True, model_name, f"Downloaded in {elapsed:.1f}s"
        
    except Exception as e:
        error_msg = str(e)
        print(f"❌ {model_name}: {error_msg}")
        return False, model_name, error_msg

def main():
    """
    Main function to download all local LLMs sequentially
    """
    print("🚀 Starting Local LLM Download Process (Sequential)")
    print("=" * 60)
    print(f"📦 Models to download: {len(MODELS)}")
    for name, model_id in MODELS.items():
        print(f"   • {name}: {model_id}")
    print("=" * 60)
    
    start_time = time.time()
    results = []
    
    # Download models sequentially for better bandwidth utilization
    for i, (name, model_id) in enumerate(MODELS.items(), 1):
        print(f"\n📥 [{i}/{len(MODELS)}] Processing: {name}")
        print("-" * 40)
        
        try:
            success, model_name, message = download_model((model_id, name))
            results.append((success, model_name, message))
        except Exception as e:
            print(f"❌ {name}: Unexpected error - {str(e)}")
            results.append((False, name, str(e)))
        
        # Brief pause between downloads
        if i < len(MODELS):
            print(f"⏳ Preparing next download...")
            time.sleep(2)
    
    # Print summary
    total_time = time.time() - start_time
    successful = sum(1 for success, _, _ in results if success)
    
    print("\n" + "=" * 60)
    print("📊 DOWNLOAD SUMMARY")
    print("=" * 60)
    print(f"⏱️  Total time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    print(f"✅ Completed: {successful}/{len(MODELS)} models")
    
    print("\n📋 Model Status:")
    for success, name, message in results:
        status = "✅" if success else "❌"
        print(f"  {status} {name}: {message}")
    
    if successful < len(MODELS):
        failed_count = len(MODELS) - successful
        print(f"\n⚠️  {failed_count} model(s) failed to download")
        print("   You can retry failed downloads by running this script again")
    
    print("\n📁 Models are cached in your Hugging Face cache directory")
    print("   (Usually ~/.cache/huggingface/ or %USERPROFILE%\.cache\huggingface\)")
    
    return 0 if successful == len(MODELS) else 1

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n❌ Download interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)