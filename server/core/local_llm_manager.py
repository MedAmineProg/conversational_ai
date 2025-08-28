import time
import logging
import torch
import gc
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig,
    pipeline
)
import psutil
import threading
from datetime import datetime

# Configure logging
logger = logging.getLogger(__name__)

class ModelStatus(Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"
    MEMORY_ERROR = "memory_error"

@dataclass
class LocalLLMResponse:
    content: str
    model: str
    response_time: float
    tokens_used: int
    memory_used_mb: float
    gpu_memory_used_mb: float
    metadata: Dict[str, Any] = None

@dataclass
class LocalModelConfig:
    name: str
    model_id: str
    max_memory_mb: int
    quantization: str  # "4bit", "8bit", "none"
    max_tokens: int
    temperature: float
    device_map: str
    torch_dtype: str
    status: ModelStatus = ModelStatus.UNLOADED
    last_used: Optional[datetime] = None
    load_time: float = 0.0
    error_message: Optional[str] = None

class LocalLLMManager:
    """Manager for local LLM models optimized for 4GB VRAM"""
    
    def __init__(self, config_path: str = None):
        self.models: Dict[str, LocalModelConfig] = {}
        self.loaded_models: Dict[str, Any] = {}  # model_name -> (tokenizer, model, pipeline)
        self.current_model: Optional[str] = None
        self.max_vram_mb = 4096  # 4GB VRAM limit
        self.memory_threshold = 0.8  # Use 80% of available VRAM
        self.lock = threading.Lock()
        
        # Initialize default model configurations
        self._init_default_models()
        
        # Check GPU availability
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            logger.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
            logger.info(f"Available VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
        else:
            logger.warning("No GPU detected, using CPU (will be slower)")
    
    def _init_default_models(self):
        """Initialize default model configurations optimized for 4GB VRAM"""
        
        # Quantization config for 4-bit loading
        quantization_config = {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": "float16",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_quant_type": "nf4"
        }
        
        # Get the models directory path
        import os
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models")
        
        self.models = {
            "llama-3.2-3b": LocalModelConfig(
                name="llama-3.2-3b",
                model_id=os.path.join(models_dir, "meta-llama--Llama-3.2-3B-Instruct") if os.path.exists(os.path.join(models_dir, "meta-llama--Llama-3.2-3B-Instruct")) else "meta-llama/Llama-3.2-3B-Instruct",
                max_memory_mb=2800,
                quantization="4bit",
                max_tokens=512,
                temperature=0.7,
                device_map="auto",
                torch_dtype="float16"
            ),
            "phi-3-mini": LocalModelConfig(
                name="phi-3-mini",
                model_id="microsoft/Phi-3-mini-4k-instruct",  # Fallback to HF if local not found
                max_memory_mb=2500,
                quantization="4bit",
                max_tokens=512,
                temperature=0.7,
                device_map="auto",
                torch_dtype="float16"
            ),
            "gemma-2b": LocalModelConfig(
                name="gemma-2b",
                model_id=os.path.join(models_dir, "google--gemma-2b-it") if os.path.exists(os.path.join(models_dir, "google--gemma-2b-it")) else "google/gemma-2b-it",
                max_memory_mb=1800,
                quantization="4bit",
                max_tokens=512,
                temperature=0.7,
                device_map="auto",
                torch_dtype="float16"
            ),
            "qwen2.5-3b": LocalModelConfig(
                name="qwen2.5-3b",
                model_id=os.path.join(models_dir, "Qwen--Qwen2.5-3B-Instruct") if os.path.exists(os.path.join(models_dir, "Qwen--Qwen2.5-3B-Instruct")) else "Qwen/Qwen2.5-3B-Instruct",
                max_memory_mb=2600,
                quantization="4bit",
                max_tokens=512,
                temperature=0.7,
                device_map="auto",
                torch_dtype="float16"
            )
        }
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics"""
        memory_info = {
            "ram_used_mb": psutil.virtual_memory().used / 1024**2,
            "ram_available_mb": psutil.virtual_memory().available / 1024**2,
            "ram_percent": psutil.virtual_memory().percent
        }
        
        if self.device == "cuda" and torch.cuda.is_available():
            memory_info.update({
                "gpu_memory_allocated_mb": torch.cuda.memory_allocated() / 1024**2,
                "gpu_memory_reserved_mb": torch.cuda.memory_reserved() / 1024**2,
                "gpu_memory_free_mb": (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved()) / 1024**2
            })
        
        return memory_info
    
    def _clear_gpu_memory(self):
        """Clear GPU memory cache"""
        if self.device == "cuda":
            torch.cuda.empty_cache()
            gc.collect()
    
    def _unload_model(self, model_name: str):
        """Unload a specific model from memory"""
        if model_name in self.loaded_models:
            logger.info(f"Unloading model: {model_name}")
            del self.loaded_models[model_name]
            self.models[model_name].status = ModelStatus.UNLOADED
            self._clear_gpu_memory()
            
            if self.current_model == model_name:
                self.current_model = None
    
    def _check_memory_availability(self, model_config: LocalModelConfig) -> bool:
        """Check if there's enough memory to load the model"""
        memory_info = self.get_memory_usage()
        
        if self.device == "cuda":
            available_gpu_mb = memory_info.get("gpu_memory_free_mb", 0)
            required_mb = model_config.max_memory_mb
            
            if available_gpu_mb < required_mb:
                logger.warning(f"Insufficient GPU memory. Required: {required_mb}MB, Available: {available_gpu_mb:.1f}MB")
                return False
        
        return True
    
    async def load_model(self, model_name: str) -> bool:
        """Load a specific model into memory"""
        with self.lock:
            if model_name not in self.models:
                logger.error(f"Model {model_name} not found in configuration")
                return False
            
            model_config = self.models[model_name]
            
            # Check if model is already loaded
            if model_config.status == ModelStatus.LOADED:
                logger.info(f"Model {model_name} already loaded")
                self.current_model = model_name
                model_config.last_used = datetime.now()
                return True
            
            # Check memory availability
            if not self._check_memory_availability(model_config):
                # Try to free memory by unloading other models
                for other_model in list(self.loaded_models.keys()):
                    if other_model != model_name:
                        self._unload_model(other_model)
                
                # Check again after cleanup
                if not self._check_memory_availability(model_config):
                    model_config.status = ModelStatus.MEMORY_ERROR
                    model_config.error_message = "Insufficient memory"
                    return False
            
            try:
                logger.info(f"Loading model: {model_name} ({model_config.model_id})")
                model_config.status = ModelStatus.LOADING
                start_time = time.time()
                
                # Configure quantization
                quantization_config = None
                if model_config.quantization == "4bit":
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4"
                    )
                
                # Load tokenizer
                tokenizer = AutoTokenizer.from_pretrained(
                    model_config.model_id,
                    trust_remote_code=True
                )
                
                # Add padding token if not present
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                
                # Load model with special handling for Phi-3
                model_kwargs = {
                    "quantization_config": quantization_config,
                    "device_map": model_config.device_map,
                    "torch_dtype": getattr(torch, model_config.torch_dtype),
                    "trust_remote_code": True,
                    "low_cpu_mem_usage": True
                }
                
                # Add eager attention for Phi-3 models to fix DynamicCache issue
                if 'phi-3' in model_config.name.lower() or 'phi-3' in model_config.model_id.lower():
                    model_kwargs["attn_implementation"] = "eager"
                    logger.info(f"Using eager attention implementation for Phi-3 model: {model_name}")
                
                model = AutoModelForCausalLM.from_pretrained(
                    model_config.model_id,
                    **model_kwargs
                )
                
                # Create text generation pipeline
                text_pipeline = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tokenizer,
                    device_map=model_config.device_map,
                    torch_dtype=getattr(torch, model_config.torch_dtype)
                )
                
                # Store loaded components
                self.loaded_models[model_name] = {
                    "tokenizer": tokenizer,
                    "model": model,
                    "pipeline": text_pipeline
                }
                
                # Update model status
                model_config.status = ModelStatus.LOADED
                model_config.load_time = time.time() - start_time
                model_config.last_used = datetime.now()
                model_config.error_message = None
                self.current_model = model_name
                
                logger.info(f"Model {model_name} loaded successfully in {model_config.load_time:.2f}s")
                
                # Log memory usage
                memory_info = self.get_memory_usage()
                if self.device == "cuda":
                    logger.info(f"GPU memory usage: {memory_info['gpu_memory_allocated_mb']:.1f}MB")
                
                return True
                
            except Exception as e:
                logger.error(f"Failed to load model {model_name}: {str(e)}")
                model_config.status = ModelStatus.ERROR
                model_config.error_message = str(e)
                return False
    
    async def generate_response(self, prompt: str, model_name: str = None, **kwargs) -> LocalLLMResponse:
        """Generate response using local model"""
        # Use current model if none specified
        if model_name is None:
            model_name = self.current_model
        
        if model_name is None:
            raise ValueError("No model specified and no current model loaded")
        
        # Load model if not already loaded
        if not await self.load_model(model_name):
            raise RuntimeError(f"Failed to load model {model_name}")
        
        model_config = self.models[model_name]
        model_components = self.loaded_models[model_name]
        
        start_time = time.time()
        memory_before = self.get_memory_usage()
        
        try:
            # Prepare generation parameters
            max_tokens = kwargs.get("max_tokens", model_config.max_tokens)
            temperature = kwargs.get("temperature", model_config.temperature)
            
            # Format prompt for chat models
            if "instruct" in model_config.model_id.lower() or "chat" in model_config.model_id.lower():
                formatted_prompt = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
            else:
                formatted_prompt = prompt
            
            # Generate response with Phi-3 specific handling
            pipeline = model_components["pipeline"]
            
            # Special generation parameters for Phi-3 models
            generation_kwargs = {
                "max_new_tokens": max_tokens,
                "temperature": temperature,
                "do_sample": True,
                "pad_token_id": pipeline.tokenizer.eos_token_id,
                "return_full_text": False
            }
            
            # Add Phi-3 specific fixes for DynamicCache issue
            if 'phi-3' in model_name.lower():
                generation_kwargs.update({
                    "use_cache": False,  # Disable caching to avoid DynamicCache issues
                    "past_key_values": None
                })
                logger.info(f"Using Phi-3 specific generation parameters for {model_name}")
            
            outputs = pipeline(
                formatted_prompt,
                **generation_kwargs
            )
            
            # Extract generated text
            generated_text = outputs[0]["generated_text"].strip()
            
            # Calculate metrics
            response_time = time.time() - start_time
            memory_after = self.get_memory_usage()
            
            # Estimate token usage
            tokenizer = model_components["tokenizer"]
            input_tokens = len(tokenizer.encode(formatted_prompt))
            output_tokens = len(tokenizer.encode(generated_text))
            total_tokens = input_tokens + output_tokens
            
            # Update model usage
            model_config.last_used = datetime.now()
            
            return LocalLLMResponse(
                content=generated_text,
                model=model_name,
                response_time=response_time,
                tokens_used=total_tokens,
                memory_used_mb=memory_after["ram_used_mb"] - memory_before["ram_used_mb"],
                gpu_memory_used_mb=memory_after.get("gpu_memory_allocated_mb", 0) - memory_before.get("gpu_memory_allocated_mb", 0),
                metadata={
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "model_id": model_config.model_id,
                    "quantization": model_config.quantization,
                    "device": self.device
                }
            )
            
        except Exception as e:
            logger.error(f"Error generating response with {model_name}: {str(e)}")
            raise RuntimeError(f"Generation failed: {str(e)}")
    
    def get_available_models(self) -> List[str]:
        """Get list of available model names"""
        return list(self.models.keys())
    
    def get_model_status(self, model_name: str = None) -> Dict[str, Any]:
        """Get status information for a model or all models"""
        if model_name:
            if model_name not in self.models:
                return {"error": "Model not found"}
            
            config = self.models[model_name]
            return {
                "name": config.name,
                "model_id": config.model_id,
                "status": config.status.value,
                "last_used": config.last_used.isoformat() if config.last_used else None,
                "load_time": config.load_time,
                "error_message": config.error_message,
                "memory_requirement_mb": config.max_memory_mb
            }
        else:
            return {
                model_name: self.get_model_status(model_name)
                for model_name in self.models.keys()
            }
    
    def unload_all_models(self):
        """Unload all models from memory"""
        logger.info("Unloading all local models")
        for model_name in list(self.loaded_models.keys()):
            self._unload_model(model_name)
        self.current_model = None
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        memory_info = self.get_memory_usage()
        
        stats = {
            "device": self.device,
            "loaded_models": list(self.loaded_models.keys()),
            "current_model": self.current_model,
            "memory_usage": memory_info,
            "model_stats": {}
        }
        
        for model_name, config in self.models.items():
            stats["model_stats"][model_name] = {
                "status": config.status.value,
                "load_time": config.load_time,
                "last_used": config.last_used.isoformat() if config.last_used else None
            }
        
        return stats

# Global instance
local_llm_manager = LocalLLMManager()