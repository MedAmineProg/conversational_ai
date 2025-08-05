#!/usr/bin/env python3
"""
GPU Acceleration Setup Script for Call Assistant NLU

This script helps set up GPU acceleration by:
1. Detecting current GPU and CUDA configuration
2. Installing PyTorch with CUDA support
3. Verifying GPU setup
4. Testing NLU performance with GPU acceleration
"""

import os
import sys
import subprocess
import platform

def run_command(command, description=""):
    """Run a command and return the result."""
    print(f"🔄 {description}" if description else f"🔄 Running: {command}")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: {e}")
        print(f"   Output: {e.stdout}")
        print(f"   Error: {e.stderr}")
        return None

def check_nvidia_gpu():
    """Check if NVIDIA GPU is available."""
    print("\n🔍 Checking NVIDIA GPU availability...")
    
    result = run_command("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits", 
                        "Querying GPU information")
    
    if result:
        lines = result.strip().split('\n')
        for i, line in enumerate(lines):
            parts = line.split(', ')
            if len(parts) >= 3:
                gpu_name = parts[0]
                driver_version = parts[1]
                memory_mb = parts[2]
                memory_gb = float(memory_mb) / 1024
                
                print(f"   ✅ GPU {i}: {gpu_name}")
                print(f"      Driver: {driver_version}")
                print(f"      Memory: {memory_gb:.1f} GB")
        return True
    else:
        print("   ❌ No NVIDIA GPU detected or nvidia-smi not available")
        return False

def check_cuda_version():
    """Check CUDA version."""
    print("\n🔍 Checking CUDA version...")
    
    result = run_command("nvcc --version", "Checking CUDA compiler version")
    if result:
        for line in result.split('\n'):
            if 'release' in line.lower():
                print(f"   ✅ {line.strip()}")
                # Extract CUDA version
                if 'V' in line:
                    cuda_version = line.split('V')[1].split(',')[0]
                    return cuda_version
    
    # Try alternative method
    result = run_command("nvidia-smi", "Checking CUDA via nvidia-smi")
    if result:
        for line in result.split('\n'):
            if 'CUDA Version:' in line:
                cuda_version = line.split('CUDA Version:')[1].strip().split()[0]
                print(f"   ✅ CUDA Version: {cuda_version}")
                return cuda_version
    
    print("   ⚠️  Could not determine CUDA version")
    return None

def check_current_pytorch():
    """Check current PyTorch installation."""
    print("\n🔍 Checking current PyTorch installation...")
    
    try:
        import torch
        print(f"   ✅ PyTorch version: {torch.__version__}")
        print(f"   🔧 CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"   🚀 CUDA version: {torch.version.cuda}")
            print(f"   📊 GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"      GPU {i}: {torch.cuda.get_device_name(i)}")
            return True
        else:
            print("   ⚠️  PyTorch installed without CUDA support")
            return False
    except ImportError:
        print("   ❌ PyTorch not installed")
        return False

def install_pytorch_cuda():
    """Install PyTorch with CUDA support."""
    print("\n🚀 Installing PyTorch with CUDA support...")
    
    # Determine the correct PyTorch installation command
    # For CUDA 12.x, we'll use the latest stable PyTorch
    install_commands = [
        # Uninstall current PyTorch first
        "pip uninstall torch torchvision torchaudio -y",
        # Install PyTorch with CUDA 12.1 support (most compatible)
        "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
    ]
    
    for cmd in install_commands:
        print(f"\n🔄 {cmd}")
        result = subprocess.run(cmd, shell=True)
        if result.returncode != 0:
            print(f"❌ Failed to execute: {cmd}")
            return False
    
    print("\n✅ PyTorch with CUDA support installation completed")
    return True

def verify_gpu_setup():
    """Verify that GPU setup is working correctly."""
    print("\n🧪 Verifying GPU setup...")
    
    try:
        import torch
        
        print(f"   ✅ PyTorch version: {torch.__version__}")
        print(f"   🔧 CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"   🚀 CUDA version: {torch.version.cuda}")
            print(f"   📊 GPU count: {torch.cuda.device_count()}")
            
            # Test GPU operations
            device = torch.device('cuda:0')
            print(f"   🎯 Testing GPU operations on {torch.cuda.get_device_name(0)}...")
            
            # Create test tensors
            x = torch.randn(1000, 1000).to(device)
            y = torch.randn(1000, 1000).to(device)
            
            # Perform matrix multiplication
            import time
            start_time = time.time()
            z = torch.mm(x, y)
            torch.cuda.synchronize()
            gpu_time = time.time() - start_time
            
            print(f"   ⚡ GPU matrix multiplication (1000x1000): {gpu_time:.4f}s")
            
            # Compare with CPU
            x_cpu = x.cpu()
            y_cpu = y.cpu()
            start_time = time.time()
            z_cpu = torch.mm(x_cpu, y_cpu)
            cpu_time = time.time() - start_time
            
            print(f"   💻 CPU matrix multiplication (1000x1000): {cpu_time:.4f}s")
            print(f"   📈 GPU speedup: {cpu_time/gpu_time:.1f}x")
            
            # Memory info
            memory_allocated = torch.cuda.memory_allocated(device) / 1024**3
            memory_total = torch.cuda.get_device_properties(device).total_memory / 1024**3
            print(f"   💾 GPU Memory: {memory_allocated:.2f}GB / {memory_total:.1f}GB")
            
            return True
        else:
            print("   ❌ CUDA still not available after installation")
            return False
            
    except Exception as e:
        print(f"   ❌ Error during verification: {e}")
        return False

def test_nlu_gpu_performance():
    """Test NLU performance with GPU acceleration."""
    print("\n🎯 Testing NLU performance with GPU acceleration...")
    
    try:
        # Add parent directory to path
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        
        from evaluation.production_optimized_nlu import ProductionOptimizedNLU
        
        # Initialize with GPU acceleration
        nlu = ProductionOptimizedNLU(enable_caching=True, use_gpu=True)
        
        # Test some predictions
        test_queries = [
            "Hello, I need help",
            "Can I book an appointment?",
            "This is an emergency!",
            "Is anyone available?",
            "Thank you, goodbye"
        ]
        
        print("   🔄 Running test predictions...")
        for query in test_queries:
            result = nlu.classify_intent_optimized(query)
            print(f"      '{query}' → {result.intent} ({result.confidence:.2f}) [{result.model_used}]")
        
        # Get performance stats
        stats = nlu.get_performance_stats()
        gpu_info = stats.get('gpu_memory_info', {})
        
        if gpu_info.get('gpu_available'):
            print(f"   🚀 GPU Memory Usage: {gpu_info['memory_allocated_gb']:.2f}GB / {gpu_info['memory_total_gb']:.1f}GB")
            print(f"   📊 GPU Utilization: {gpu_info['memory_utilization_percent']:.1f}%")
            print("   ✅ GPU acceleration is working!")
        else:
            print("   ⚠️  GPU acceleration not detected in NLU system")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error testing NLU GPU performance: {e}")
        return False

def main():
    """Main setup function."""
    print("🚀 GPU Acceleration Setup for Call Assistant NLU")
    print("=" * 60)
    
    # Check system requirements
    print(f"🖥️  System: {platform.system()} {platform.release()}")
    print(f"🐍 Python: {sys.version.split()[0]}")
    
    # Step 1: Check NVIDIA GPU
    if not check_nvidia_gpu():
        print("\n❌ No NVIDIA GPU detected. GPU acceleration requires an NVIDIA GPU.")
        return False
    
    # Step 2: Check CUDA
    cuda_version = check_cuda_version()
    if not cuda_version:
        print("\n⚠️  CUDA not detected. Please install CUDA drivers from NVIDIA.")
        print("   📥 Download from: https://developer.nvidia.com/cuda-downloads")
        return False
    
    # Step 3: Check current PyTorch
    pytorch_gpu_ready = check_current_pytorch()
    
    if not pytorch_gpu_ready:
        # Step 4: Install PyTorch with CUDA
        print("\n🔧 PyTorch needs to be reinstalled with CUDA support...")
        user_input = input("   ❓ Proceed with PyTorch CUDA installation? (y/N): ")
        
        if user_input.lower() in ['y', 'yes']:
            if not install_pytorch_cuda():
                print("\n❌ Failed to install PyTorch with CUDA support")
                return False
        else:
            print("\n⏹️  Installation cancelled by user")
            return False
    
    # Step 5: Verify setup
    if not verify_gpu_setup():
        print("\n❌ GPU setup verification failed")
        return False
    
    # Step 6: Test NLU performance
    if not test_nlu_gpu_performance():
        print("\n⚠️  NLU GPU testing had issues, but basic GPU setup appears to work")
    
    print("\n🎉 GPU acceleration setup completed successfully!")
    print("\n📋 Next steps:")
    print("   1. Restart your Python environment/IDE")
    print("   2. Run: python -m evaluation.production_optimized_nlu")
    print("   3. Look for 'GPU Acceleration: Enabled' in the output")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)