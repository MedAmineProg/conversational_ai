# LLM Integration for Call Assistant

This document explains how to set up and use the LLM (Large Language Model) integration for enhanced response generation in the Call Assistant.

## 🚀 Quick Setup

### 1. Install Dependencies
```bash
python setup_llm.py --install
```

### 2. Configure API Keys
```bash
python setup_llm.py --configure
```

### 3. Test Integration
```bash
python setup_llm.py --test
```

### 4. Complete Setup (All Steps)
```bash
python setup_llm.py --all
```

## 🔧 Manual Configuration

### Edit Configuration File
Edit `llm_config.json` to add your API keys:

```json
{
  "providers": {
    "groq": {
      "enabled": true,
      "api_key": "your-groq-api-key-here",
      ...
    }
  }
}
```

### Environment Variables
Alternatively, set environment variables:
```bash
GROQ_API_KEY=your-groq-api-key
OPENROUTER_API_KEY=your-openrouter-api-key
GOOGLE_AI_API_KEY=your-google-ai-api-key
HUGGINGFACE_API_KEY=your-huggingface-api-key
```

## 🌐 Supported Providers

### 1. Groq (Recommended)
- **Why**: Ultra-fast inference, excellent free tier
- **Sign up**: https://console.groq.com/
- **Models**: Llama 3.1, Llama 3.2, Mixtral
- **Free tier**: High rate limits, fast responses

### 2. OpenRouter
- **Why**: Access to 300+ models, some free
- **Sign up**: https://openrouter.ai/
- **Models**: Various free models available
- **Free tier**: Daily limits, good variety

### 3. Google AI Studio
- **Why**: Gemini models, generous free tier
- **Sign up**: https://aistudio.google.com/
- **Models**: Gemini 1.5 Flash, Gemini 1.5 Pro
- **Free tier**: High monthly limits

### 4. Hugging Face
- **Why**: Open-source models, free inference
- **Sign up**: https://huggingface.co/settings/tokens
- **Models**: Various open-source models
- **Free tier**: Rate-limited but free

### 5. Ollama (Local)
- **Why**: Complete privacy, no API costs
- **Setup**: Install Ollama locally
- **Models**: Run models on your hardware
- **Cost**: Free (uses your compute)

## 🎯 How It Works

### Intelligent Response Generation
The system uses a multi-tier approach:

1. **LLM Enhancement**: For complex queries, the system uses LLMs to generate contextual, intelligent responses
2. **Template Fallback**: If LLM fails or is unavailable, falls back to template-based responses
3. **Smart Routing**: Routes queries to appropriate models based on complexity

### Query Complexity Detection
- **Simple**: Greetings, basic questions → Fast models
- **Medium**: Information requests, appointments → Balanced models  
- **Complex**: Complaints, technical issues → High-quality models

### Provider Fallback
If the primary provider fails:
1. Tries fallback providers in order
2. Falls back to template responses
3. Ensures system always responds

## 📊 Monitoring & Performance

### Health Check
Check LLM status at: `GET /health`

```json
{
  "status": "healthy",
  "llm_status": {
    "llm_available": true,
    "llm_enabled": true,
    "fallback_mode": false,
    "manager_initialized": true
  }
}
```

### Performance Metrics
The system tracks:
- Response times per provider
- Success/failure rates
- Token usage and costs
- Model performance

## 🧪 Testing

### Test Individual Components
```bash
# Test reply generator with LLM
python -m core.reply_generator

# Test LLM integration
python test_llm_integration.py

# Test specific provider
python test_llm_integration.py --provider groq
```

### Test Queries
The system includes test cases for:
- Greetings and basic interactions
- Information requests
- Technical support queries
- Complaint handling
- Appointment scheduling

## 🔒 Security & Privacy

### API Key Security
- Store API keys in environment variables or secure config
- Never commit API keys to version control
- Use `.env` files for local development

### Data Privacy
- LLM providers may log requests (check their policies)
- For maximum privacy, use local Ollama
- Consider data sensitivity when choosing providers

## 🛠️ Troubleshooting

### Common Issues

#### LLM Not Working
1. Check API keys are correctly set
2. Verify provider is enabled in config
3. Check network connectivity
4. Review logs for specific errors

#### Slow Responses
1. Try faster models (e.g., Groq)
2. Reduce max_tokens in config
3. Check provider status
4. Consider local Ollama for speed

#### Rate Limits
1. Switch to different provider
2. Implement request throttling
3. Upgrade to paid tiers
4. Use multiple providers for load balancing

### Debug Mode
Enable detailed logging:
```python
import logging
logging.getLogger('core.llm_manager').setLevel(logging.DEBUG)
```

## 📈 Performance Optimization

### Caching
- Responses are cached to reduce API calls
- Cache TTL: 1 hour (configurable)
- Cache size: 1000 entries (configurable)

### Model Selection
- Fast models for simple queries
- Balanced models for medium complexity
- Quality models for complex issues

### Cost Management
- Monitor token usage
- Set reasonable max_tokens limits
- Use free tiers effectively
- Implement usage alerts

## 🔄 Updates & Maintenance

### Updating Dependencies
```bash
pip install -r requirements_llm.txt --upgrade
```

### Configuration Updates
- Edit `llm_config.json` for new providers
- Update model names as providers add new models
- Adjust routing logic for better performance

### Monitoring
- Check provider status regularly
- Monitor response quality
- Track usage and costs
- Update API keys before expiration

## 📞 Support

For issues with LLM integration:
1. Check this documentation
2. Review logs for error messages
3. Test with `python test_llm_integration.py`
4. Verify API keys and provider status

---

**Note**: The Call Assistant will work perfectly fine without LLM integration, using the robust template-based response system as a fallback. LLM integration simply enhances the quality and contextual awareness of responses.