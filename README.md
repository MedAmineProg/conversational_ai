# Call Assistant - Hybrid NLU System

## Project Structure

This project has been organized into a clean, maintainable structure:

### 📁 Directory Structure

```
Call Assistant/
├── 📂 capstone-report/          # Complete capstone report and LaTeX files
│   ├── Report Structure/        # Original report template structure
│   ├── tables/                  # LaTeX tables for evaluation results
│   ├── figures/                 # LaTeX figures and diagrams
│   ├── capstone_*.tex          # All capstone LaTeX files
│   └── references.bib          # Bibliography references
│
├── 📂 src/                      # Source code
│   ├── server/                  # Backend server implementation
│   │   ├── core/               # Core business logic
│   │   ├── nlu/                # NLU classifiers and models
│   │   ├── audio_processing/   # STT/TTS functionality
│   │   └── database/           # Database operations
│   └── client/                 # Frontend client code
│
├── 📂 documentation/            # All documentation and guides
│   ├── docs/                   # Technical documentation
│   ├── academic_documentation/ # Academic reports and figures
│   ├── report_template/        # Report templates
│   ├── extracted_text/         # Extracted text from PDFs
│   ├── report examples/        # Example reports
│   └── *.md files             # Various markdown documentation
│
├── 📂 scripts-utils/           # Scripts, utilities, and evaluation
│   ├── scripts/               # Deployment and setup scripts
│   ├── evaluation/            # Model evaluation and benchmarking
│   ├── database/              # Database setup utilities
│   ├── tests/                 # Test files
│   └── *.py, *.ps1 files     # Utility scripts
│
├── 📂 assets/                  # Static assets
│   ├── img/                   # Images and graphics
│   └── public/                # Public web assets
│
├── 📂 config/                  # Configuration files
│   └── requirements.txt       # Python dependencies
│
└── README.md                   # This file
```

### 🚀 Quick Start

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/yourusername/call-assistant.git
   cd call-assistant
   ```

2. **Create and Activate Virtual Environment:**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r config/requirements.txt
   pip install -r src/server/tts_requirements.txt
   pip install -r src/server/requirements_llm.txt
   ```

4. **Download Required Models:**
   ```bash
   python scripts-utils/scripts/download_local_llms.py
   ```

5. **Run the Server:**
   ```bash
   cd src/server
   python main.py
   ```

6. **Access the Client:**
   Open `src/client/index.html` in your browser

### 📱 Demo Interfaces

Multiple testing interfaces are available:
- `src/client/index.html` - Voice Call Assistant with manual audio test
- `src/client/conversation-test.html` - Conversation Test interface
- `src/client/demo-interface.html` - Live Demo Interface
- `src/client/llm-classifier-test.html` - LLM Intent Classifier Test

### 🔊 TTS Configuration

The project supports multiple Text-to-Speech providers:
- **PyTTSX3**: Default local TTS engine
- **Azure**: Microsoft Azure TTS service
- **Google**: Google Cloud TTS service
- **ElevenLabs**: High-quality voice synthesis

To configure TTS:
1. Edit `src/server/tts_config.json` to set your preferred provider
2. Add your API keys for cloud providers
3. Select voice options in the configuration file

### 📊 Project Components

- **Hybrid NLU System**: Combines rule-based, ML, and LLM approaches
- **Multi-Provider Integration**: Supports various LLM providers
- **Production Monitoring**: Real-time performance tracking
- **Comprehensive Evaluation**: Multi-dataset benchmarking
- **Academic Report**: Complete capstone documentation

### 📖 Documentation

- **Technical Report**: `documentation/academic_documentation/technical_report.md`
- **Evaluation Strategy**: `documentation/docs/CAPSTONE_EVALUATION_STRATEGY.md`
- **Implementation Guide**: `src/server/IMPLEMENTATION_GUIDE.md`

### 🔧 Development

The project follows a modular architecture with clear separation of concerns:
- **Backend**: FastAPI-based server with NLU pipeline
- **Frontend**: HTML/JS client interface
- **Evaluation**: Comprehensive benchmarking framework
- **Documentation**: Academic and technical documentation

For detailed information, refer to the documentation in the `documentation/` directory.