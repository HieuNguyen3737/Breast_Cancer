# Breast Cancer Detection App

A Flutter mobile application for breast cancer detection using TensorFlow Lite models.

## Features

- **Image Capture**: Take photos directly from camera with anti-shake guidance
- **Image Upload**: Upload existing images from gallery
- **Two Model Architectures**:
  - **Legacy Mode**: Single MobileNet model for direct classification (2 or 3 classes)
  - **Two-Stage Mode**: MobileNetV3 embedding extraction + MLP classifier (3 classes)
- **Patient Dashboard**: Track prediction history
- **Specialist Dashboard**: Review and annotate predictions

## Model Architecture

### Legacy Single Model (Default)
The app currently uses a single MobileNet model that directly classifies images into categories.

### New Two-Stage Model Architecture
The new architecture supports a more sophisticated two-stage prediction pipeline:

1. **Stage 1 - Embedding Extraction**: 
   - Model: MobileNetV3
   - Input: Image (224x224x3)
   - Output: 128-dimensional embedding vector
   - Purpose: Extract meaningful features from the input image

2. **Stage 2 - Classification**:
   - Model: MLP (Multi-Layer Perceptron)
   - Input: 128-dimensional embedding
   - Output: 3 class probabilities (benign, malignant, normal)
   - Purpose: Classify the extracted features into one of three categories

## Configuration

Edit `assets/deploy_meta.json` to configure the models:

```json
{
  "img_size": 224,
  "threshold_star": 0.525,
  "class_names": ["benign", "malignant", "normal"],
  "use_two_stage_model": false,
  "model_path": "assets/model/breast_mobilenet_patient_split.tflite",
  "embedding_model_path": "assets/model/mobilenetv3_embedding.tflite",
  "mlp_model_path": "assets/model/mlp_classifier.tflite",
  "embedding_dim": 128,
  "num_classes": 3
}
```

### Configuration Parameters:

- **`use_two_stage_model`**: Set to `true` to use the two-stage architecture (MobileNetV3 + MLP), or `false` for legacy single model
- **`model_path`**: Path to the legacy single model file (used when `use_two_stage_model` is `false`)
- **`embedding_model_path`**: Path to MobileNetV3 embedding model (used when `use_two_stage_model` is `true`)
- **`mlp_model_path`**: Path to MLP classifier model (used when `use_two_stage_model` is `true`)
- **`class_names`**: List of class labels in order matching the model output
- **`img_size`**: Input image size for preprocessing
- **`embedding_dim`**: Dimension of embedding vectors (typically 128)
- **`num_classes`**: Number of output classes (typically 3: benign, malignant, normal)

## Adding Your Models

### For Two-Stage Architecture:

1. Train your MobileNetV3 model to extract 128D embeddings from breast images
2. Export it as `mobilenetv3_embedding.tflite`
3. Train your MLP classifier on the embeddings with 3-class output
4. Export it as `mlp_classifier.tflite`
5. Place both files in `assets/model/` directory
6. Update `assets/deploy_meta.json` with `"use_two_stage_model": true`

### For Legacy Single Model:

1. Train your single classification model
2. Export it as TFLite format
3. Place it in `assets/model/` directory
4. Update `assets/deploy_meta.json` with the correct `model_path` and `"use_two_stage_model": false`

## Model Requirements

### Embedding Model (MobileNetV3)
- **Input**: `[1, 224, 224, 3]` - Float32 tensor (normalized to [-1, 1])
- **Output**: `[1, 128]` - Float32 tensor (128D embedding vector)

### MLP Classifier Model
- **Input**: `[1, 128]` - Float32 tensor (embedding vector)
- **Output**: `[1, 3]` - Float32 tensor (probabilities for 3 classes)

### Legacy Model
- **Input**: `[1, 224, 224, 3]` - Float32 tensor (normalized to [-1, 1])
- **Output**: `[1, 1]` for binary or `[1, 3]` for multiclass

## Building and Running

1. Ensure you have Flutter SDK installed
2. Install dependencies:
   ```bash
   flutter pub get
   ```

3. Run on device or simulator:
   ```bash
   flutter run
   ```

## Development

- **Language**: Dart with Flutter framework
- **ML Framework**: TensorFlow Lite
- **Supported Platforms**: Android, iOS
- **Minimum Requirements**: 
  - Flutter SDK >= 3.3.0
  - Dart SDK >= 3.3.0

## File Structure

```
lib/
├── main.dart                          # App entry point
├── models/
│   └── prediction_record.dart         # Data models
├── services/
│   ├── tflite_service.dart           # TFLite model service (supports both architectures)
│   └── mock_storage.dart             # In-memory storage
└── screens/
    ├── role_selection.dart           # Initial role selection
    ├── patient_dashboard.dart        # Patient interface
    ├── specialist_dashboard.dart     # Specialist interface
    ├── camera_capture.dart           # Camera capture screen
    ├── prediction_result.dart        # Prediction results display
    ├── prediction_detail.dart        # Detailed prediction view
    └── patient_form.dart             # Patient information form

assets/
├── deploy_meta.json                  # Model configuration
└── model/
    ├── breast_mobilenet_patient_split.tflite  # Legacy model
    ├── mobilenetv3_embedding.tflite           # Embedding extraction model
    └── mlp_classifier.tflite                  # MLP classification model
```

## Migration from Legacy to Two-Stage Model

1. Keep your existing legacy model in place
2. Add the new embedding and MLP models to `assets/model/`
3. Update `pubspec.yaml` to include new model files (already configured)
4. Update `assets/deploy_meta.json`:
   - Set `"use_two_stage_model": true`
   - Verify `embedding_model_path` and `mlp_model_path` are correct
5. Test the app to ensure it works with the new architecture
6. The app will automatically use the two-stage pipeline

## Notes

- The app normalizes input images to [-1, 1] range using `(pixel / 127.5) - 1.0`
- All models should be exported with compatible input/output shapes
- The two-stage architecture provides better interpretability through embeddings
- Embeddings can be saved for further analysis or similarity searches

## Disclaimer

This app is for research and educational purposes. The predictions are not medical diagnoses and should not be used as a substitute for professional medical advice. Always consult with qualified healthcare professionals for medical decisions.
