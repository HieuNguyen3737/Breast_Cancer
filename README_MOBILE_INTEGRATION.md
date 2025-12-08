# Mobile Integration Guide: Two-Model TFLite Workflow

## Overview

This document describes the mobile inference pipeline for breast cancer classification using a two-stage TFLite model workflow. The system uses:

1. **MobileNetV3 Embedding Model**: Extracts a 128-dimensional feature embedding from input images
2. **MLP Classifier Model**: Takes selected features (via masking) and outputs 3-class softmax predictions

This approach provides better modularity, interpretability, and allows for feature selection optimization.

## Architecture

### Inference Pipeline

```
Input Image (PNG/JPG)
    ↓
[Preprocessing]
- Center crop to square
- Resize to 224×224
- Normalize with ImageNet mean/std
    ↓
[MobileNetV3 Embedding Model]
- Input: [1, 224, 224, 3] float32
- Output: [1, 128] float32 embedding
    ↓
[Feature Selection via Mask]
- Apply mask_indices to select k features
- Output: [k] float32 selected features
    ↓
[MLP Classifier Model]
- Input: [k] float32 selected features  
- Output: [1, 3] float32 softmax probabilities
    ↓
[Post-processing]
- Argmax for predicted class
- Return label, probabilities, confidence
```

### Class Labels

The classifier outputs probabilities for 3 classes:
- **benign**: Non-cancerous tissue
- **malignant**: Cancerous tissue
- **normal**: Normal/healthy tissue

## File Structure

### Core Implementation Files

```
lib/
├── tflite/
│   └── inference_service.dart    # Two-model inference service
└── widgets/
    └── inference_example.dart    # UI demo widget
```

### Asset Files (Required)

Place the following files in your Flutter project:

```
assets/
└── models/
    ├── mobilenetv3_128.tflite      # Embedding model (MobileNetV3)
    ├── mlp_selected.tflite         # Classifier model (MLP)
    ├── mask_indices.json           # Feature selection indices
    └── labels.json                 # Class labels (optional)
```

### Helper Scripts

```
scripts/
└── convert_mask_npy_to_json.py   # Convert numpy mask to JSON
```

## Setup Instructions

### 1. Model Preparation

#### a. Export ONNX Models (Python)

If you have PyTorch models, export them to ONNX format:

```python
import torch

# Export embedding model
embedding_model = ...  # Your MobileNetV3 model
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    embedding_model,
    dummy_input,
    'mobilenetv3_128.onnx',
    input_names=['input'],
    output_names=['embedding'],
    opset_version=13,
    dynamic_axes={'input': {0: 'batch'}, 'embedding': {0: 'batch'}}
)

# Export classifier model
classifier_model = ...  # Your MLP model
dummy_embedding = torch.randn(1, k)  # k = number of selected features
torch.onnx.export(
    classifier_model,
    dummy_embedding,
    'mlp_selected.onnx',
    input_names=['embedding'],
    output_names=['probabilities'],
    opset_version=13,
    dynamic_axes={'embedding': {0: 'batch'}, 'probabilities': {0: 'batch'}}
)
```

#### b. Convert ONNX to TFLite

Use `onnx-tf` and TensorFlow to convert to TFLite:

```bash
# Install dependencies
pip install onnx onnx-tf tensorflow

# Convert ONNX to TensorFlow SavedModel
onnx-tf convert -i mobilenetv3_128.onnx -o mobilenetv3_128_saved_model
onnx-tf convert -i mlp_selected.onnx -o mlp_selected_saved_model

# Convert to TFLite
python convert_to_tflite.py
```

Example `convert_to_tflite.py`:

```python
import tensorflow as tf

# Convert embedding model
converter = tf.lite.TFLiteConverter.from_saved_model('mobilenetv3_128_saved_model')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float32]
tflite_model = converter.convert()

with open('mobilenetv3_128.tflite', 'wb') as f:
    f.write(tflite_model)

# Convert classifier model
converter = tf.lite.TFLiteConverter.from_saved_model('mlp_selected_saved_model')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float32]
tflite_model = converter.convert()

with open('mlp_selected.tflite', 'wb') as f:
    f.write(tflite_model)

print("TFLite models created successfully!")
```

**Note**: The current implementation expects float32 models. For quantized INT8 models, you would need to:
1. Apply quantization during TFLite conversion
2. Modify `InferenceService` to handle Uint8List input/output
3. Add quantization/dequantization steps with scale and zero-point parameters

### 2. Prepare Mask Indices

Convert the numpy mask array to JSON format:

```bash
# From repository root
python scripts/convert_mask_npy_to_json.py

# Or with custom paths
python scripts/convert_mask_npy_to_json.py path/to/mask_used.npy path/to/mask_indices.json
```

This creates `mask_indices.json` containing the indices of selected features, e.g.:
```json
[0, 5, 12, 15, 23, 27, ...]
```

### 3. Prepare Labels File (Optional)

Create `labels.json` with class names:

```json
["benign", "malignant", "normal"]
```

Or with additional metadata:

```json
{
  "labels": ["benign", "malignant", "normal"],
  "description": "Breast cancer classification labels"
}
```

If not provided, default labels from the code will be used.

### 4. Copy Assets to Flutter Project

```bash
# Create assets directory
mkdir -p assets/models/

# Copy model files
cp mobilenetv3_128.tflite assets/models/
cp mlp_selected.tflite assets/models/
cp mask_indices.json assets/models/
cp labels.json assets/models/  # Optional
```

### 5. Update pubspec.yaml

The `pubspec.yaml` has already been updated with required dependencies and assets:

```yaml
dependencies:
  tflite_flutter: ^0.12.1
  image: ^4.5.4
  image_picker: ^1.1.2
  # ... other dependencies

flutter:
  assets:
    - assets/models/mobilenetv3_128.tflite
    - assets/models/mlp_selected.tflite
    - assets/models/mask_indices.json
    - assets/models/labels.json
```

### 6. Install Dependencies

```bash
flutter pub get
```

## Usage

### Basic Usage in Your App

```dart
import 'package:flutter/material.dart';
import 'lib/widgets/inference_example.dart';

// Add route in main.dart
class MyApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      routes: {
        '/inference-demo': (context) => const InferenceExample(),
        // ... other routes
      },
    );
  }
}
```

### Using InferenceService Directly

```dart
import 'dart:io';
import 'package:your_app/tflite/inference_service.dart';

// Create service
final inferenceService = InferenceService(numThreads: 4);

// Load models
await inferenceService.loadModels();

// Run prediction
final result = await inferenceService.predictFromFile(imageFile);

print('Predicted: ${result['label']}');
print('Confidence: ${result['confidence']}');
print('Probabilities: ${result['probabilities']}');
print('Total time: ${result['total_time_ms']} ms');

// Clean up
inferenceService.close();
```

### Result Format

The `predictFromFile` method returns:

```dart
{
  'label': 'malignant',                    // Predicted class name
  'probabilities': [0.05, 0.92, 0.03],    // Probabilities for each class
  'confidence': 0.92,                      // Confidence of prediction
  'predicted_class_index': 1,              // Index of predicted class
  'embedding_time_ms': 45,                 // Embedding extraction time
  'classification_time_ms': 3,             // Classification time
  'preprocessing_time_ms': 12,             // Image preprocessing time
  'total_time_ms': 60                      // Total inference time
}
```

## Performance Considerations

### Threading

The `InferenceService` uses configurable threading for TFLite inference:

```dart
// Default: 4 threads
final service = InferenceService(numThreads: 4);

// For better performance on multi-core devices
final service = InferenceService(numThreads: 8);

// For single-core or battery-constrained scenarios
final service = InferenceService(numThreads: 2);
```

### Hardware Acceleration (Advanced)

For GPU or NNAPI acceleration, modify the interpreter options in `inference_service.dart`:

```dart
// GPU Delegate (requires tflite_flutter_helper)
_embeddingInterpreter = await Interpreter.fromAsset(
  'assets/models/mobilenetv3_128.tflite',
  options: InterpreterOptions()
    ..addDelegate(GpuDelegate()),
);

// NNAPI Delegate (Android only)
_embeddingInterpreter = await Interpreter.fromAsset(
  'assets/models/mobilenetv3_128.tflite',
  options: InterpreterOptions()
    ..addDelegate(NnApiDelegate()),
);
```

**Note**: Hardware delegates require additional setup and may not work with all model operations.

### Typical Performance

On a mid-range mobile device (e.g., Android with Snapdragon 7-series):
- Preprocessing: ~10-20 ms
- Embedding extraction: ~30-60 ms
- Classification: ~1-5 ms
- **Total**: ~50-85 ms

Performance varies based on:
- Device hardware (CPU, GPU)
- Model size and complexity
- Number of threads
- Image size and format

## Testing

### 1. Run Helper Script

```bash
cd scripts
python convert_mask_npy_to_json.py
```

Verify output contains valid indices in range [0, 127].

### 2. Copy Assets

Ensure all four required files are in `assets/models/`:
- `mobilenetv3_128.tflite`
- `mlp_selected.tflite`
- `mask_indices.json`
- `labels.json`

### 3. Install Dependencies

```bash
flutter pub get
```

### 4. Launch App

```bash
flutter run
```

Navigate to the Inference Demo page and test with sample images.

### 5. Verify Predictions

Test with known images:
1. Select an image from gallery or camera
2. Verify prediction displays correctly
3. Check probabilities sum to ~1.0
4. Verify timing metrics are reasonable
5. Test with multiple images

### 6. Python Validation (Optional)

For additional validation, compare TFLite output with Python pipeline:

```python
import numpy as np
import tensorflow as tf
from PIL import Image

# Load models
embedding_model = tf.lite.Interpreter('mobilenetv3_128.tflite')
embedding_model.allocate_tensors()

classifier_model = tf.lite.Interpreter('mlp_selected.tflite')
classifier_model.allocate_tensors()

# Load mask
with open('mask_indices.json', 'r') as f:
    mask_indices = json.load(f)

# Preprocess image (match Flutter preprocessing)
img = Image.open('test_image.jpg')
# ... resize, crop, normalize ...

# Run embedding
embedding_model.set_tensor(0, preprocessed_image)
embedding_model.invoke()
embedding = embedding_model.get_tensor(embedding_model.get_output_details()[0]['index'])

# Apply mask
masked_embedding = embedding[0][mask_indices]

# Run classifier
classifier_model.set_tensor(0, masked_embedding.reshape(1, -1))
classifier_model.invoke()
probabilities = classifier_model.get_tensor(classifier_model.get_output_details()[0]['index'])

print(f"Probabilities: {probabilities}")
```

Compare the output with Flutter app predictions to verify consistency.

## Troubleshooting

### Model Loading Fails

**Error**: `Failed to load model: ...`

**Solutions**:
1. Verify TFLite files are in correct location: `assets/models/`
2. Check `pubspec.yaml` includes asset paths
3. Run `flutter pub get` after updating pubspec
4. Check TFLite files are not corrupted
5. Verify model file names match exactly

### Shape Mismatch

**Error**: `Invalid embedding model input shape: ...`

**Solutions**:
1. Verify embedding model outputs 128-D embedding
2. Check MobileNetV3 model was exported correctly
3. Ensure input size is 224×224×3

### Mask Indices Out of Range

**Error**: `Invalid mask index: ...`

**Solutions**:
1. Verify `mask_indices.json` contains only values in [0, 127]
2. Re-run `convert_mask_npy_to_json.py` with correct numpy file
3. Check mask was generated for 128-D embedding

### Poor Performance

**Solutions**:
1. Increase number of threads: `InferenceService(numThreads: 8)`
2. Use hardware acceleration (GPU/NNAPI)
3. Reduce image quality before passing to inference
4. Consider model quantization (INT8)

### Incorrect Predictions

**Solutions**:
1. Verify preprocessing matches training pipeline
2. Check ImageNet normalization constants
3. Validate TFLite conversion preserved model accuracy
4. Test with Python pipeline and compare outputs

## Integration with Existing App

The two-model workflow is designed to coexist with the existing single-model system:

1. **Existing code is preserved**: `lib/services/tflite_service.dart` remains unchanged
2. **New code is in separate files**: `lib/tflite/inference_service.dart`
3. **New UI widget**: `lib/widgets/inference_example.dart` 
4. **Separate assets**: New models in `assets/models/` (note the plural)
5. **Opt-in usage**: Add route to your app to access the new inference demo

Users can access both workflows:
- Original: Single model at `assets/model/breast_mobilenet_patient_split.tflite`
- New: Two-model pipeline at `assets/models/mobilenetv3_128.tflite` + `mlp_selected.tflite`

## Backward Compatibility

All existing functionality is preserved:
- ✅ Original TFLiteService continues to work
- ✅ Existing screens and workflows unchanged
- ✅ Original model assets still loaded
- ✅ No breaking changes to app structure

The new two-model workflow is an **addition**, not a replacement.

## Future Enhancements

Potential improvements:
1. **Model quantization**: INT8 quantization for smaller size and faster inference
2. **Batch processing**: Process multiple images in a single inference call
3. **Model caching**: Keep models in memory between predictions
4. **Progressive loading**: Load models on-demand instead of at startup
5. **A/B testing**: Compare single-model vs two-model accuracy
6. **Explainability**: Visualize which features contribute to predictions
7. **On-device training**: Update MLP classifier with new data

## License

This implementation follows the license of the parent Breast_Cancer repository.

## Support

For questions or issues:
1. Check this README first
2. Review code comments in `inference_service.dart`
3. Test with the demo widget in `inference_example.dart`
4. Open an issue in the GitHub repository

---

**Last Updated**: 2024
**Version**: 1.0
