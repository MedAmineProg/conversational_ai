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

1. **Install Dependencies:**
   ```bash
   pip install -r config/requirements.txt
   ```

2. **Run the Server:**
   ```bash
   cd src/server
   python main.py
   ```

3. **Access the Client:**
   Open `src/client/index.html` in your browser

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