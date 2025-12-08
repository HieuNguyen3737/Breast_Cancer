# Configuration Examples

This document provides example configurations for different model setups.

## Example 1: Legacy Single Model (Binary Classification)

For a simple binary classification model (malignant vs non-malignant):

```json
{
  "img_size": 224,
  "threshold_star": 0.525,
  "softmax_output": false,
  "class_names": ["benign", "malignant"],
  "use_two_stage_model": false,
  "model_path": "assets/model/breast_mobilenet_patient_split.tflite",
  "description": "Binary classification: malignant vs benign"
}
```

## Example 2: Legacy Single Model (3-Class Multiclass)

For a single model with 3 classes:

```json
{
  "img_size": 224,
  "threshold_star": 0.525,
  "softmax_output": true,
  "class_names": ["benign", "malignant", "normal"],
  "use_two_stage_model": false,
  "model_path": "assets/model/breast_mobilenet_multiclass.tflite",
  "num_classes": 3,
  "description": "Three-class classification: benign, malignant, normal"
}
```

## Example 3: Two-Stage Model (MobileNetV3 + MLP)

For the new two-stage architecture:

```json
{
  "img_size": 224,
  "threshold_star": 0.525,
  "softmax_output": true,
  "class_names": ["benign", "malignant", "normal"],
  "use_two_stage_model": true,
  "embedding_model_path": "assets/model/mobilenetv3_embedding.tflite",
  "mlp_model_path": "assets/model/mlp_classifier.tflite",
  "embedding_dim": 128,
  "num_classes": 3,
  "description": "Two-stage: MobileNetV3 embeddings + MLP classifier"
}
```

## Example 4: Two-Stage with Different Embedding Size

If your embedding model outputs 256D instead of 128D:

```json
{
  "img_size": 224,
  "class_names": ["benign", "malignant", "normal"],
  "use_two_stage_model": true,
  "embedding_model_path": "assets/model/mobilenetv3_embedding_256d.tflite",
  "mlp_model_path": "assets/model/mlp_classifier_256d.tflite",
  "embedding_dim": 256,
  "num_classes": 3,
  "description": "Two-stage with 256D embeddings"
}
```

## Example 5: Custom Image Size

If your model uses 299x299 images (e.g., InceptionV3-based):

```json
{
  "img_size": 299,
  "class_names": ["benign", "malignant", "normal"],
  "use_two_stage_model": true,
  "embedding_model_path": "assets/model/inceptionv3_embedding.tflite",
  "mlp_model_path": "assets/model/mlp_classifier.tflite",
  "embedding_dim": 128,
  "num_classes": 3,
  "description": "Two-stage with InceptionV3 (299x299 input)"
}
```

## Configuration Field Reference

### Required Fields:

- **`img_size`** (number): Input image size for preprocessing (e.g., 224, 299)
- **`class_names`** (array): List of class labels in order
- **`use_two_stage_model`** (boolean): Whether to use two-stage architecture

### Legacy Model Fields (when `use_two_stage_model` is false):

- **`model_path`** (string): Path to the TFLite model file
- **`threshold_star`** (number, optional): Threshold for binary classification
- **`softmax_output`** (boolean): Whether model outputs softmax probabilities

### Two-Stage Model Fields (when `use_two_stage_model` is true):

- **`embedding_model_path`** (string): Path to embedding extraction model
- **`mlp_model_path`** (string): Path to MLP classifier model
- **`embedding_dim`** (number): Dimension of embedding vectors
- **`num_classes`** (number): Number of output classes

### Optional Fields:

- **`description`** (string): Human-readable description of configuration

## Switching Between Architectures

To switch from legacy to two-stage:

1. Backup your current `deploy_meta.json`:
   ```bash
   cp assets/deploy_meta.json assets/deploy_meta.json.backup
   ```

2. Update configuration to use two-stage model:
   ```bash
   # Edit assets/deploy_meta.json
   # Change "use_two_stage_model": false to true
   # Add embedding_model_path and mlp_model_path
   ```

3. Rebuild the app:
   ```bash
   flutter clean
   flutter pub get
   flutter run
   ```

To revert to legacy:

1. Restore backup or update configuration:
   ```bash
   # Edit assets/deploy_meta.json
   # Change "use_two_stage_model": true to false
   ```

2. Rebuild:
   ```bash
   flutter clean
   flutter pub get
   flutter run
   ```

## Testing Configuration

After changing configuration, verify it loads correctly:

1. Run the app with debug logging enabled
2. Check Flutter logs for model loading messages:
   ```
   flutter logs
   ```

3. Look for messages like:
   - For two-stage: "Two-Stage Model Details"
   - For legacy: "Legacy Model Details"

4. Take a test photo and verify prediction works

## Common Issues

### Wrong Configuration Format
**Error**: JSON parse error
**Solution**: Validate JSON syntax using a JSON validator

### Model Files Not Found
**Error**: "Failed to load model: Unable to open file"
**Solution**: 
- Check file paths in configuration
- Ensure model files exist in `assets/model/`
- Verify `pubspec.yaml` includes model files

### Incompatible Model Shapes
**Error**: "Shape mismatch" or "Invalid tensor"
**Solution**:
- Verify embedding model outputs correct dimension (e.g., 128)
- Ensure MLP model expects same input dimension
- Check `embedding_dim` matches actual model output

### Class Names Mismatch
**Error**: Wrong predictions or label "unknown"
**Solution**:
- Verify `class_names` order matches training
- Check number of classes matches model output

## Best Practices

1. **Always test configuration changes** with a test image before deploying
2. **Keep backups** of working configurations
3. **Document your models** in the description field
4. **Version your models** in the filename (e.g., `mobilenetv3_v2.tflite`)
5. **Use meaningful names** for model files
6. **Validate models** in Python before adding to app

## Performance Tips

- **Smaller models**: Use quantization to reduce size
- **Optimize for mobile**: Use MobileNet variants
- **Test on real devices**: Emulators may have different performance
- **Monitor memory**: Large models may cause OOM on older devices

## Questions?

If you have questions about configuration, check:
- README.md - General app documentation
- MODEL_GUIDE.md - Model training and integration guide
- [GitHub Issues](https://github.com/HieuNguyen3737/Breast_Cancer/issues)
