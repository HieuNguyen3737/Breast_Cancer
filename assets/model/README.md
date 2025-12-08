# Model Files Information

## Current Model Files

This directory contains the TensorFlow Lite model files used by the app.

### Existing Models:

1. **`breast_mobilenet_patient_split.tflite`** (2.4 MB)
   - Legacy single-model for classification
   - Input: [1, 224, 224, 3]
   - Output: [1, 1] or [1, 3] depending on training
   - Status: ✅ Active (default)

### Placeholder Models (Need Replacement):

2. **`mobilenetv3_embedding.tflite`** (Empty placeholder)
   - Purpose: Extract 128D embeddings from images
   - Required Input: [1, 224, 224, 3]
   - Required Output: [1, 128]
   - Status: ⚠️ **PLACEHOLDER - Replace with trained model**

3. **`mlp_classifier.tflite`** (Empty placeholder)
   - Purpose: Classify embeddings into 3 classes
   - Required Input: [1, 128]
   - Required Output: [1, 3]
   - Status: ⚠️ **PLACEHOLDER - Replace with trained model**

## How to Add Your Models

### Option 1: Use Legacy Single Model (Current Setup)

The app is currently configured to use the legacy single model. No action needed unless you want to replace it with a different model.

To replace the legacy model:
```bash
# Replace with your trained model
cp your_model.tflite assets/model/breast_mobilenet_patient_split.tflite

# Or update deploy_meta.json to point to your model file
```

### Option 2: Use Two-Stage Architecture

To enable the new two-stage architecture:

1. **Train your models** following the guide in `MODEL_GUIDE.md`

2. **Replace placeholder files**:
   ```bash
   # Copy your trained embedding model
   cp your_mobilenetv3_embedding.tflite assets/model/mobilenetv3_embedding.tflite
   
   # Copy your trained MLP classifier
   cp your_mlp_classifier.tflite assets/model/mlp_classifier.tflite
   ```

3. **Update configuration** in `assets/deploy_meta.json`:
   ```json
   {
     "use_two_stage_model": true,
     ...
   }
   ```

4. **Rebuild the app**:
   ```bash
   flutter clean
   flutter pub get
   flutter run
   ```

## Model Requirements

### For MobileNetV3 Embedding Model:
- Input shape: `[1, 224, 224, 3]` (batch, height, width, channels)
- Input type: `float32`
- Input range: `[-1.0, 1.0]` (normalized)
- Output shape: `[1, 128]` (batch, embedding_dim)
- Output type: `float32`

### For MLP Classifier Model:
- Input shape: `[1, 128]` (batch, embedding_dim)
- Input type: `float32`
- Output shape: `[1, 3]` (batch, num_classes)
- Output type: `float32` (softmax probabilities)
- Class order: [benign, malignant, normal]

## Important Notes

⚠️ **The placeholder model files are empty and will cause the app to crash if two-stage mode is enabled without proper models.**

✅ **Current default configuration uses legacy single model, which works correctly.**

🔧 **To use two-stage architecture, you MUST:**
1. Replace placeholder files with actual trained models
2. Update `deploy_meta.json` to enable two-stage mode
3. Rebuild the app

## Verifying Your Models

Before adding models to the app, test them in Python:

```python
import tensorflow as tf

# Test embedding model
interp = tf.lite.Interpreter(model_path='mobilenetv3_embedding.tflite')
interp.allocate_tensors()
print("Embedding model input:", interp.get_input_details()[0]['shape'])
print("Embedding model output:", interp.get_output_details()[0]['shape'])

# Test MLP model
interp = tf.lite.Interpreter(model_path='mlp_classifier.tflite')
interp.allocate_tensors()
print("MLP model input:", interp.get_input_details()[0]['shape'])
print("MLP model output:", interp.get_output_details()[0]['shape'])
```

## Getting Help

- See `MODEL_GUIDE.md` for detailed training instructions
- See `CONFIG_EXAMPLES.md` for configuration examples
- Check the main `README.md` for app documentation
- Open an issue on GitHub for questions

## File Size Guidelines

For optimal mobile performance:
- Embedding model: < 5 MB recommended
- MLP model: < 2 MB recommended
- Total: < 10 MB for both models

Use TensorFlow Lite quantization to reduce model size:
```python
converter.optimizations = [tf.lite.Optimize.DEFAULT]
```
