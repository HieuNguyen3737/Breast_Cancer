# Model Preparation Guide

This guide explains how to prepare and integrate your TensorFlow Lite models into the Breast Cancer Detection app.

## Overview

The app supports two architectures:

1. **Legacy Single Model**: Direct image classification
2. **Two-Stage Model**: Embedding extraction + MLP classification

## Two-Stage Model Architecture (Recommended)

### Stage 1: MobileNetV3 Embedding Model

This model extracts meaningful features (embeddings) from breast images.

#### Training Requirements:
- **Input**: Breast images (224x224x3)
- **Output**: 128-dimensional feature vector
- **Preprocessing**: Normalize pixels to [-1, 1] range using `(pixel / 127.5) - 1.0`
- **Architecture**: MobileNetV3 or similar efficient CNN

#### Example Training Code (Python/TensorFlow):

```python
import tensorflow as tf
from tensorflow import keras

# Build embedding extraction model
base_model = tf.keras.applications.MobileNetV3Small(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# Add global average pooling and projection to 128D
x = keras.layers.GlobalAveragePooling2D()(base_model.output)
x = keras.layers.Dense(256, activation='relu')(x)
embeddings = keras.layers.Dense(128, activation=None, name='embeddings')(x)

embedding_model = keras.Model(inputs=base_model.input, outputs=embeddings)

# Train with your dataset
# ... training code ...

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(embedding_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save the model
with open('mobilenetv3_embedding.tflite', 'wb') as f:
    f.write(tflite_model)
```

#### Verify Model Signature:

```python
import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path='mobilenetv3_embedding.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input shape:", input_details[0]['shape'])   # Should be [1, 224, 224, 3]
print("Input type:", input_details[0]['dtype'])    # Should be float32
print("Output shape:", output_details[0]['shape'])  # Should be [1, 128]
print("Output type:", output_details[0]['dtype'])   # Should be float32
```

### Stage 2: MLP Classifier Model

This model classifies the embeddings into three classes.

#### Training Requirements:
- **Input**: 128-dimensional embedding vector
- **Output**: 3 class probabilities (benign, malignant, normal)
- **Architecture**: Multi-layer perceptron (MLP) with softmax output

#### Example Training Code:

```python
import tensorflow as tf
from tensorflow import keras

# First, extract embeddings from all your training images using the embedding model
# embeddings_train shape: (num_samples, 128)
# labels_train shape: (num_samples, 3) - one-hot encoded

# Build MLP classifier
mlp_model = keras.Sequential([
    keras.layers.Input(shape=(128,)),
    keras.layers.Dense(256, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(3, activation='softmax')  # 3 classes
])

mlp_model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train on embeddings
mlp_model.fit(
    embeddings_train, 
    labels_train,
    validation_split=0.2,
    epochs=50,
    batch_size=32
)

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(mlp_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save the model
with open('mlp_classifier.tflite', 'wb') as f:
    f.write(tflite_model)
```

#### Verify Model Signature:

```python
import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path='mlp_classifier.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input shape:", input_details[0]['shape'])   # Should be [1, 128]
print("Input type:", input_details[0]['dtype'])    # Should be float32
print("Output shape:", output_details[0]['shape'])  # Should be [1, 3]
print("Output type:", output_details[0]['dtype'])   # Should be float32
```

## Legacy Single Model Architecture

For backward compatibility, you can also use a single model that directly classifies images.

### Training Requirements:
- **Input**: Breast images (224x224x3)
- **Output**: 
  - Binary: [1, 1] - single probability value
  - Multiclass: [1, 3] - three class probabilities
- **Preprocessing**: Normalize pixels to [-1, 1] range

### Example Training Code:

```python
import tensorflow as tf
from tensorflow import keras

# Build model
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

x = keras.layers.GlobalAveragePooling2D()(base_model.output)
x = keras.layers.Dense(256, activation='relu')(x)
x = keras.layers.Dropout(0.3)(x)
output = keras.layers.Dense(3, activation='softmax')(x)  # 3 classes

model = keras.Model(inputs=base_model.input, outputs=output)

# Train model
# ... training code ...

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('breast_cancer_classifier.tflite', 'wb') as f:
    f.write(tflite_model)
```

## Integration Steps

### For Two-Stage Model:

1. **Prepare your models**:
   - Train MobileNetV3 embedding model → `mobilenetv3_embedding.tflite`
   - Extract embeddings from training data
   - Train MLP classifier on embeddings → `mlp_classifier.tflite`

2. **Add models to app**:
   ```bash
   cp mobilenetv3_embedding.tflite assets/model/
   cp mlp_classifier.tflite assets/model/
   ```

3. **Update configuration** (`assets/deploy_meta.json`):
   ```json
   {
     "use_two_stage_model": true,
     "embedding_model_path": "assets/model/mobilenetv3_embedding.tflite",
     "mlp_model_path": "assets/model/mlp_classifier.tflite",
     "class_names": ["benign", "malignant", "normal"],
     "img_size": 224,
     "embedding_dim": 128,
     "num_classes": 3
   }
   ```

4. **Rebuild app**:
   ```bash
   flutter clean
   flutter pub get
   flutter build apk  # or flutter build ios
   ```

### For Legacy Single Model:

1. **Prepare your model**:
   - Train classification model → `my_model.tflite`

2. **Add model to app**:
   ```bash
   cp my_model.tflite assets/model/
   ```

3. **Update configuration**:
   ```json
   {
     "use_two_stage_model": false,
     "model_path": "assets/model/my_model.tflite",
     "class_names": ["benign", "malignant", "normal"],
     "img_size": 224
   }
   ```

4. **Rebuild app**:
   ```bash
   flutter clean
   flutter pub get
   flutter build apk
   ```

## Testing Your Models

### Test in Python (before converting):

```python
import tensorflow as tf
import numpy as np
from PIL import Image

# Test embedding model
def test_embedding_model(image_path):
    interpreter = tf.lite.Interpreter(model_path='mobilenetv3_embedding.tflite')
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Load and preprocess image
    img = Image.open(image_path).resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = (img_array / 127.5) - 1.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Run inference
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    embeddings = interpreter.get_tensor(output_details[0]['index'])
    
    print("Embedding shape:", embeddings.shape)
    print("First 5 values:", embeddings[0][:5])
    return embeddings

# Test MLP model
def test_mlp_model(embeddings):
    interpreter = tf.lite.Interpreter(model_path='mlp_classifier.tflite')
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Run inference
    interpreter.set_tensor(input_details[0]['index'], embeddings)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]['index'])
    
    class_names = ['benign', 'malignant', 'normal']
    pred_class = np.argmax(predictions[0])
    
    print("\nPredictions:", predictions[0])
    print("Predicted class:", class_names[pred_class])
    print("Confidence:", predictions[0][pred_class])

# Run end-to-end test
embeddings = test_embedding_model('test_image.jpg')
test_mlp_model(embeddings)
```

## Important Notes

### Class Order
Ensure the class names in `deploy_meta.json` match the order used during training:
- Index 0 → "benign"
- Index 1 → "malignant"  
- Index 2 → "normal"

### Image Preprocessing
The app applies these preprocessing steps:
1. Resize to 224x224 (or size specified in config)
2. Convert to RGB (if needed)
3. Normalize to [-1, 1] using: `(pixel / 127.5) - 1.0`

Your model must expect the same preprocessing.

### Model Size
- Keep models small for mobile deployment (< 10MB recommended)
- Use quantization to reduce size:
  ```python
  converter.optimizations = [tf.lite.Optimize.DEFAULT]
  converter.target_spec.supported_types = [tf.float16]
  ```

### Performance
- MobileNetV3 is optimized for mobile devices
- Embedding extraction is fast (~50-100ms on modern phones)
- MLP inference is very fast (~5-10ms)
- Total prediction time: ~100-150ms for two-stage model

## Troubleshooting

### Model won't load
- Check file paths in `deploy_meta.json`
- Verify model files are in `assets/model/` directory
- Ensure models are valid TFLite format
- Check input/output tensor shapes match expectations

### Wrong predictions
- Verify class order matches training
- Check image preprocessing matches training
- Test models in Python first before deploying

### App crashes
- Check Flutter logs: `flutter logs`
- Verify tensor shapes are correct
- Ensure enough memory for models

## Support

For issues or questions, please check:
- TensorFlow Lite documentation: https://www.tensorflow.org/lite
- Flutter TFLite plugin: https://pub.dev/packages/tflite_flutter
- Repository issues: [GitHub Issues](https://github.com/HieuNguyen3737/Breast_Cancer/issues)
