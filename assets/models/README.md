# Two-Model TFLite Assets

This directory should contain the following files for the two-model inference workflow:

## Required Files

1. **mobilenetv3_128.tflite** (not included in git)
   - MobileNetV3 embedding model
   - Input: [1, 224, 224, 3] float32 (RGB image)
   - Output: [1, 128] float32 (embedding)

2. **mlp_selected.tflite** (not included in git)
   - MLP classifier model
   - Input: [k] float32 (selected features from embedding)
   - Output: [1, 3] float32 (softmax probabilities for benign/malignant/normal)

3. **mask_indices.json** (not included in git)
   - JSON array of integer indices for feature selection
   - Example: [0, 5, 10, 15, ...]
   - All indices must be in range [0, 127]
   - Generated using: `scripts/convert_mask_npy_to_json.py`

4. **labels.json** (not included in git)
   - JSON array of class labels
   - Example: ["benign", "malignant", "normal"]
   - Optional: defaults are used if not provided

## Example Files Provided

- **labels.json.example** - Template for labels file
- **mask_indices.json.example** - Template for mask indices file (example with 26 features)

To use the example files:
```bash
cp labels.json.example labels.json
cp mask_indices.json.example mask_indices.json
```

## Setup Instructions

See `README_MOBILE_INTEGRATION.md` in the project root for complete setup instructions, including:
- How to convert ONNX models to TFLite
- How to generate mask_indices.json from numpy files
- Testing and validation steps

## File Sizes (Approximate)

- mobilenetv3_128.tflite: ~5-15 MB (depending on optimization)
- mlp_selected.tflite: ~100-500 KB (depending on number of features and layers)
- mask_indices.json: <1 KB
- labels.json: <1 KB

## Note

The .tflite and actual JSON files are excluded from git due to size and deployment considerations.
Users must generate or obtain these files separately and place them in this directory.
