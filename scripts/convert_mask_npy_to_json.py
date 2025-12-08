#!/usr/bin/env python3
"""
Convert mask_used.npy to mask_indices.json for Flutter app

This script reads a numpy array containing boolean mask values and converts
it to a JSON file containing the indices of True values. This is used for
feature selection in the two-model TFLite workflow.

Usage:
    python convert_mask_npy_to_json.py

Input:
    models/mask_used.npy - Boolean numpy array (or indices array) indicating which 
                           features from the 128-D embedding to use

Output:
    models/mask_indices.json - JSON array of integer indices

Example:
    If mask_used.npy contains: [True, False, True, False, ...]
    Output will be: [0, 2, ...]
    
    If mask_used.npy contains: [0, 5, 10, ...]
    Output will be: [0, 5, 10, ...]
"""

import numpy as np
import json
import os
import sys


def convert_mask_to_indices(input_path, output_path):
    """
    Convert numpy mask array to JSON indices file
    
    Args:
        input_path (str): Path to input .npy file
        output_path (str): Path to output .json file
    """
    try:
        # Load the numpy array
        print(f"Loading mask from: {input_path}")
        mask = np.load(input_path)
        
        print(f"Mask shape: {mask.shape}")
        print(f"Mask dtype: {mask.dtype}")
        
        # Check if mask is boolean or integer
        if mask.dtype == bool:
            # Boolean mask - extract indices where True
            indices = np.where(mask)[0].tolist()
            print(f"Boolean mask detected. Found {len(indices)} True values.")
        elif mask.dtype in [np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]:
            # Integer array - use directly as indices
            indices = mask.tolist()
            print(f"Integer mask detected. Found {len(indices)} indices.")
        else:
            # Try to interpret as indices anyway
            print(f"Warning: Unexpected dtype {mask.dtype}. Attempting to convert to int...")
            indices = mask.astype(int).tolist()
        
        # Validate indices early
        if not indices:
            raise ValueError("No indices found in mask!")
        
        # Flatten if multidimensional
        if isinstance(indices[0], list):
            indices = [item for sublist in indices for item in sublist]
            print(f"Flattened multidimensional array to {len(indices)} indices.")
        
        # Check that all indices are within valid range [0, 127]
        max_embedding_dim = 128
        invalid_indices = [idx for idx in indices if idx < 0 or idx >= max_embedding_dim]
        
        if invalid_indices:
            print(f"Warning: Found {len(invalid_indices)} indices outside valid range [0, 127]")
            print(f"Invalid indices (first 10): {invalid_indices[:10]}")
            # Filter out invalid indices
            indices = [idx for idx in indices if 0 <= idx < max_embedding_dim]
            print(f"Filtered to {len(indices)} valid indices.")
        
        # Sort indices for better readability
        indices = sorted(indices)
        
        # Save to JSON
        print(f"Saving {len(indices)} indices to: {output_path}")
        with open(output_path, 'w') as f:
            json.dump(indices, f, indent=2)
        
        print("Conversion successful!")
        print(f"Sample indices (first 10): {indices[:10]}")
        print(f"Sample indices (last 10): {indices[-10:]}")
        
        return indices
        
    except FileNotFoundError:
        print(f"Error: File not found: {input_path}")
        print(f"Please ensure the file exists at the specified path.")
        sys.exit(1)
    except Exception as e:
        print(f"Error during conversion: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main function"""
    # Define paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    
    # Default paths
    input_path = os.path.join(repo_root, 'models', 'mask_used.npy')
    output_path = os.path.join(repo_root, 'models', 'mask_indices.json')
    
    # Check if custom paths are provided via command line
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    
    print("=" * 60)
    print("Mask NPY to JSON Converter")
    print("=" * 60)
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print()
    
    # Check if input file exists
    if not os.path.exists(input_path):
        print(f"Error: Input file does not exist: {input_path}")
        print()
        print("Usage:")
        print(f"  python {os.path.basename(__file__)} [input_path] [output_path]")
        print()
        print("Default paths:")
        print(f"  Input:  models/mask_used.npy")
        print(f"  Output: models/mask_indices.json")
        sys.exit(1)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    
    # Convert
    indices = convert_mask_to_indices(input_path, output_path)
    
    print()
    print("=" * 60)
    print(f"Successfully converted {len(indices)} feature indices")
    print("=" * 60)
    
    # Additional info for Flutter integration
    print()
    print("Next steps for Flutter integration:")
    print("1. Copy the generated mask_indices.json to assets/models/")
    print("2. Ensure assets/models/ is listed in pubspec.yaml")
    print("3. The InferenceService will load this file automatically")
    print()


if __name__ == '__main__':
    main()
