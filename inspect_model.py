#!/usr/bin/env python3
"""
Inspect the saved model structure to understand the correct key names.
"""

import pickle
import os

def inspect_model():
    model_path = os.path.join(
        os.path.dirname(__file__),
        'evaluation_results',
        'final_aligned_model_20250815_162547.pkl'
    )
    
    print(f"Inspecting model at: {model_path}")
    
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        print(f"\nModel data type: {type(model_data)}")
        
        if isinstance(model_data, dict):
            print(f"\nKeys in model data: {list(model_data.keys())}")
            
            for key, value in model_data.items():
                print(f"\n{key}:")
                print(f"  Type: {type(value)}")
                
                if hasattr(value, '__class__'):
                    print(f"  Class: {value.__class__.__name__}")
                
                if hasattr(value, 'shape'):
                    print(f"  Shape: {value.shape}")
                
                if hasattr(value, 'classes_'):
                    print(f"  Classes: {list(value.classes_)}")
                
                if key == 'accuracy':
                    print(f"  Value: {value}")
                
                if key == 'timestamp':
                    print(f"  Value: {value}")
        
        else:
            print(f"Model data is not a dictionary: {model_data}")
    
    except Exception as e:
        print(f"Error inspecting model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    inspect_model()
