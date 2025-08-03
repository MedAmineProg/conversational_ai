#!/usr/bin/env python3
"""
Setup script for Enhanced NLU components
This script downloads and installs the required models for the enhanced NLU system.
"""

import subprocess
import sys
import logging
import os
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_command(command, description):
    """Run a command and handle errors"""
    logger.info(f"Running: {description}")
    logger.info(f"Command: {' '.join(command)}")
    
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        logger.info(f"✓ {description} completed successfully")
        if result.stdout:
            logger.info(f"Output: {result.stdout.strip()}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ {description} failed")
        logger.error(f"Error: {e.stderr.strip() if e.stderr else str(e)}")
        return False
    except FileNotFoundError:
        logger.error(f"✗ Command not found: {command[0]}")
        return False

def install_spacy_model():
    """Install the spaCy English model"""
    logger.info("Installing spaCy English model...")
    
    # Try to install the small English model
    commands_to_try = [
        ([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], "spaCy small English model"),
        (["python", "-m", "spacy", "download", "en_core_web_sm"], "spaCy small English model (fallback)"),
    ]
    
    for command, description in commands_to_try:
        if run_command(command, description):
            return True
    
    logger.warning("Could not install spaCy model automatically.")
    logger.info("Please run manually: python -m spacy download en_core_web_sm")
    return False

def verify_installations():
    """Verify that all required packages are installed"""
    logger.info("Verifying installations...")
    
    try:
        # Test spaCy
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
            logger.info("✓ spaCy and en_core_web_sm model are working")
        except OSError:
            logger.warning("⚠ spaCy is installed but en_core_web_sm model is missing")
            return False
        
        # Test transformers
        try:
            import transformers
            logger.info("✓ transformers library is available")
        except ImportError:
            logger.warning("⚠ transformers library is not installed")
            return False
        
        # Test torch
        try:
            import torch
            logger.info("✓ PyTorch is available")
        except ImportError:
            logger.warning("⚠ PyTorch is not installed")
            return False
        
        # Test numpy
        try:
            import numpy
            logger.info("✓ NumPy is available")
        except ImportError:
            logger.warning("⚠ NumPy is not installed")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"Error during verification: {e}")
        return False

def test_enhanced_classifier():
    """Test the enhanced intent classifier"""
    logger.info("Testing enhanced intent classifier...")
    
    try:
        # Add the project root to Python path
        project_root = Path(__file__).parent.parent
        sys.path.insert(0, str(project_root))
        
        from server.nlu.enhanced_intent_classifier import classify_intent_and_extract_entities
        
        # Test basic classification
        test_text = "Hello, I'd like to speak to an agent please"
        intent, entities, confidence = classify_intent_and_extract_entities(test_text)
        
        logger.info(f"Test input: '{test_text}'")
        logger.info(f"Result: Intent={intent}, Entities={entities}, Confidence={confidence:.2f}")
        
        if intent and confidence > 0:
            logger.info("✓ Enhanced intent classifier is working")
            return True
        else:
            logger.warning("⚠ Enhanced intent classifier returned unexpected results")
            return False
            
    except Exception as e:
        logger.error(f"✗ Error testing enhanced classifier: {e}")
        logger.error("This might be normal if dependencies are not fully installed yet")
        return False

def main():
    """Main setup function"""
    logger.info("=== Enhanced NLU Setup ===")
    logger.info("Setting up enhanced NLU components for Call Assistant")
    
    # Check if we're in a virtual environment
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        logger.info("✓ Running in virtual environment")
    else:
        logger.warning("⚠ Not running in virtual environment - consider activating venv")
    
    success = True
    
    # Install spaCy model
    if not install_spacy_model():
        success = False
    
    # Verify installations
    if not verify_installations():
        success = False
        logger.error("Some dependencies are missing. Please install them manually:")
        logger.error("pip install transformers torch numpy scikit-learn")
        logger.error("python -m spacy download en_core_web_sm")
    
    # Test the enhanced classifier
    if success:
        test_enhanced_classifier()
    
    if success:
        logger.info("\n🎉 Enhanced NLU setup completed successfully!")
        logger.info("The Call Assistant now uses:")
        logger.info("  • Transformer-based intent classification")
        logger.info("  • spaCy-powered entity extraction")
        logger.info("  • Context-aware conversation handling")
        logger.info("  • Improved confidence scoring")
    else:
        logger.error("\n❌ Setup completed with errors")
        logger.error("Please resolve the issues above and run the script again")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)