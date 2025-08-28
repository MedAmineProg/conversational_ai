# Local LLM Setup Guide

## Quick Start

This guide will help you set up local LLM integration in under 10 minutes.

## Prerequisites

- **Python 3.8+**
- **4GB+ VRAM** (NVIDIA GPU recommended)
- **16GB+ RAM**
- **20GB+ free disk space**
- **Windows/Linux/macOS**

## Step 1: Install Dependencies

```bash
# Navigate to project directory
cd "C:\Users\abidm\Call Assistant"

# Install local LLM requirements
pip install -r server/requirements_local_llm.txt

# Optional: Install CUDA support for faster inference
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Step 2: Configure Local LLM

Edit `server/llm_config.json` and ensure the local_llm section is enabled:

```json
{
  "local_llm": {
    "enabled": true,
    "max_vram_mb": 4096,
    "quantization": "4bit",
    "device_map": "auto",
    "torch_dtype": "float16"
  }
}
```

## Step 3: Test the Setup

```bash
# Start the server
python server/main.py

# The server will automatically download models on first use
# This may take 10-15 minutes for the initial download
```

## Step 4: Verify Installation

1. **Check Server Logs**: Look for "LocalLLMProvider initialized" message
2. **Test API**: Send a test request to verify local LLM responses
3. **Monitor Performance**: Check `performance_metrics.json` for statistics

## Quick Configuration Options

### For Low VRAM (2-3GB)
```json
{
  "local_llm": {
    "enabled": true,
    "max_vram_mb": 2048,
    "quantization": "8bit",
    "models": {
      "gemma-2b": {
        "model_id": "google/gemma-2b-it",
        "priority": 1
      }
    }
  }
}
```

### For High Performance (8GB+ VRAM)
```json
{
  "local_llm": {
    "enabled": true,
    "max_vram_mb": 8192,
    "quantization": "4bit",
    "torch_dtype": "float16",
    "models": {
      "llama-3.2-3b": {
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "priority": 1
      },
      "phi-3-mini": {
        "model_id": "microsoft/Phi-3-mini-4k-instruct",
        "priority": 2
      }
    }
  }
}
```

## Troubleshooting

### Common Issues

**"CUDA out of memory"**
- Reduce `max_vram_mb` to 2048 or lower
- Close other GPU applications
- Use 8bit quantization

**"Model download failed"**
- Check internet connection
- Ensure sufficient disk space
- Try downloading manually with `huggingface-hub`

**"Import errors"**
- Reinstall requirements: `pip install -r server/requirements_local_llm.txt --force-reinstall`
- Check Python version: `python --version`

### Performance Tips

1. **First Run**: Models download automatically (~3-5GB each)
2. **Warm-up**: First inference takes 30-60 seconds
3. **Subsequent Runs**: Much faster (~2-5 seconds per response)
4. **Memory**: Monitor VRAM usage in Task Manager/nvidia-smi

## Testing Commands

```bash
# Test local LLM directly
python -c "
from server.core.local_llm_manager import LocalLLMManager
import asyncio

async def test():
    manager = LocalLLMManager()
    response = await manager.generate_response('Hello, how are you?', 'llama-3.2-3b')
    print(f'Response: {response.content}')
    print(f'Time: {response.response_time:.2f}s')

asyncio.run(test())
"

# Run model evaluation
python -c "
from server.core.model_evaluator import ModelEvaluator
from server.core.llm_manager import llm_manager
import asyncio

async def evaluate():
    evaluator = ModelEvaluator(llm_manager)
    results = await evaluator.run_full_evaluation(['local_llm'])
    print('Evaluation completed!')
    print(f'Results: {results}')

asyncio.run(evaluate())
"
```

## Next Steps

1. **Monitor Performance**: Check `performance_metrics.json` regularly
2. **Tune Configuration**: Adjust settings based on your hardware
3. **Add Custom Models**: Extend the model list in configuration
4. **Integrate with Applications**: Use the LLM manager in your code

## Support

For detailed documentation, see `LOCAL_LLM_INTEGRATION.md`.

For issues:
1. Check server logs for error messages
2. Verify hardware requirements
3. Test with minimal configuration first
4. Monitor system resources during operation

## Hardware Recommendations

| Use Case | GPU | RAM | Storage |
|----------|-----|-----|----------|
| Basic | RTX 3060 (4GB) | 16GB | 25GB SSD |
| Standard | RTX 4060 (8GB) | 32GB | 50GB SSD |
| Advanced | RTX 4070+ (12GB+) | 32GB+ | 100GB+ SSD |

---

**Estimated Setup Time**: 10-30 minutes (depending on download speed)
**First Model Load**: 10-15 minutes
**Subsequent Loads**: 30-60 seconds