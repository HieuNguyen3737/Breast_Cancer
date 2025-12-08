# Migration Guide: Chuyển đổi sang kiến trúc hai mô hình mới

Hướng dẫn này giúp bạn chuyển từ cấu trúc mô hình đơn lẻ cũ sang kiến trúc hai giai đoạn mới với MobileNetV3 + MLP.

## Tổng quan

### Kiến trúc cũ (Legacy):
- **Một mô hình duy nhất**: Phân loại trực tiếp từ ảnh
- **Đầu vào**: Ảnh (224×224×3)
- **Đầu ra**: 2 lớp (malignant/non-malignant) hoặc 3 lớp (benign/malignant/normal)

### Kiến trúc mới (Two-Stage):
- **Giai đoạn 1**: MobileNetV3 trích xuất embedding 128 chiều
- **Giai đoạn 2**: MLP phân loại embedding thành 3 lớp
- **Ưu điểm**: 
  - Tách biệt feature extraction và classification
  - Embedding có thể dùng cho các tác vụ khác (similarity search, clustering)
  - Dễ fine-tune và cập nhật classifier

## Các bước chuyển đổi

### Bước 1: Chuẩn bị dữ liệu huấn luyện

Bạn sẽ cần:
- Dataset ảnh có nhãn (benign, malignant, normal)
- Ảnh đã được tiền xử lý theo đúng cách app yêu cầu

### Bước 2: Huấn luyện mô hình MobileNetV3 Embedding

```python
import tensorflow as tf
from tensorflow import keras
import numpy as np

# 1. Load và chuẩn bị dữ liệu
def load_images(image_paths, labels):
    """
    image_paths: danh sách đường dẫn ảnh
    labels: nhãn tương ứng (0=benign, 1=malignant, 2=normal)
    """
    images = []
    for path in image_paths:
        img = tf.keras.preprocessing.image.load_img(path, target_size=(224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        # Normalize về [-1, 1] giống như app
        img_array = (img_array / 127.5) - 1.0
        images.append(img_array)
    return np.array(images), np.array(labels)

# 2. Xây dựng mô hình embedding
base_model = tf.keras.applications.MobileNetV3Small(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'  # Bắt đầu từ pretrained weights
)

# Giữ một số layer cuối để fine-tune
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Thêm các layer để tạo embedding 128D
x = keras.layers.GlobalAveragePooling2D()(base_model.output)
x = keras.layers.Dense(256, activation='relu')(x)
x = keras.layers.Dropout(0.3)(x)
embeddings = keras.layers.Dense(128, activation=None, name='embeddings')(x)

embedding_model = keras.Model(inputs=base_model.input, outputs=embeddings)

# 3. Tạo model tạm để huấn luyện (với classification head)
classifier = keras.layers.Dense(3, activation='softmax', name='classifier')(embeddings)
training_model = keras.Model(inputs=base_model.input, outputs=classifier)

training_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 4. Huấn luyện
X_train, y_train = load_images(train_image_paths, train_labels)
X_val, y_val = load_images(val_image_paths, val_labels)

history = training_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    callbacks=[
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(patience=3)
    ]
)

# 5. Lưu mô hình embedding (chỉ phần embedding, không có classifier)
embedding_model.save('embedding_model_keras')

# 6. Chuyển sang TFLite
converter = tf.lite.TFLiteConverter.from_saved_model('embedding_model_keras')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('mobilenetv3_embedding.tflite', 'wb') as f:
    f.write(tflite_model)

print("✅ Đã tạo mobilenetv3_embedding.tflite")
```

### Bước 3: Trích xuất embeddings từ toàn bộ dataset

```python
# Load mô hình TFLite embedding
interpreter = tf.lite.Interpreter(model_path='mobilenetv3_embedding.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def extract_embedding(image_path):
    """Trích xuất embedding từ một ảnh"""
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = (img_array / 127.5) - 1.0
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    embedding = interpreter.get_tensor(output_details[0]['index'])
    
    return embedding[0]

# Trích xuất embeddings cho toàn bộ dataset
train_embeddings = []
train_labels = []

for img_path, label in zip(train_image_paths, train_labels):
    emb = extract_embedding(img_path)
    train_embeddings.append(emb)
    train_labels.append(label)

train_embeddings = np.array(train_embeddings)
train_labels = np.array(train_labels)

print(f"✅ Đã trích xuất {len(train_embeddings)} embeddings")
print(f"   Shape: {train_embeddings.shape}")  # Should be (N, 128)
```

### Bước 4: Huấn luyện mô hình MLP

```python
# 1. Xây dựng mô hình MLP
mlp_model = keras.Sequential([
    keras.layers.Input(shape=(128,)),
    keras.layers.Dense(256, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(3, activation='softmax', name='output')
], name='mlp_classifier')

mlp_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 2. Huấn luyện trên embeddings
mlp_history = mlp_model.fit(
    train_embeddings, train_labels,
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    callbacks=[
        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(patience=5)
    ]
)

# 3. Lưu mô hình
mlp_model.save('mlp_model_keras')

# 4. Chuyển sang TFLite
converter = tf.lite.TFLiteConverter.from_saved_model('mlp_model_keras')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_mlp = converter.convert()

with open('mlp_classifier.tflite', 'wb') as f:
    f.write(tflite_mlp)

print("✅ Đã tạo mlp_classifier.tflite")
```

### Bước 5: Kiểm tra mô hình

```python
def test_two_stage_pipeline(image_path):
    """Test toàn bộ pipeline hai giai đoạn"""
    
    # Stage 1: Extract embedding
    emb_interp = tf.lite.Interpreter(model_path='mobilenetv3_embedding.tflite')
    emb_interp.allocate_tensors()
    
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = (img_array / 127.5) - 1.0
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)
    
    emb_interp.set_tensor(emb_interp.get_input_details()[0]['index'], img_array)
    emb_interp.invoke()
    embedding = emb_interp.get_tensor(emb_interp.get_output_details()[0]['index'])
    
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding sample: {embedding[0][:5]}")
    
    # Stage 2: Classify embedding
    mlp_interp = tf.lite.Interpreter(model_path='mlp_classifier.tflite')
    mlp_interp.allocate_tensors()
    
    mlp_interp.set_tensor(mlp_interp.get_input_details()[0]['index'], embedding)
    mlp_interp.invoke()
    predictions = mlp_interp.get_tensor(mlp_interp.get_output_details()[0]['index'])
    
    class_names = ['benign', 'malignant', 'normal']
    pred_class = np.argmax(predictions[0])
    
    print(f"\nPredictions: {predictions[0]}")
    print(f"Predicted class: {class_names[pred_class]}")
    print(f"Confidence: {predictions[0][pred_class]:.2%}")
    
    return predictions[0]

# Test với một vài ảnh
test_two_stage_pipeline('test_image_benign.jpg')
test_two_stage_pipeline('test_image_malignant.jpg')
test_two_stage_pipeline('test_image_normal.jpg')
```

### Bước 6: Tích hợp vào app

```bash
# 1. Copy các mô hình vào thư mục assets
cp mobilenetv3_embedding.tflite /path/to/app/assets/model/
cp mlp_classifier.tflite /path/to/app/assets/model/

# 2. Cập nhật deploy_meta.json
# Sửa file assets/deploy_meta.json:
```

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
  "description": "Two-stage model: MobileNetV3 + MLP"
}
```

```bash
# 3. Rebuild app
cd /path/to/app
flutter clean
flutter pub get
flutter run

# 4. Kiểm tra logs
flutter logs
# Tìm dòng "Two-Stage Model Details" để xác nhận đã load đúng
```

### Bước 7: Kiểm thử trong app

1. Mở app trên thiết bị/emulator
2. Chụp hoặc upload một ảnh test
3. Kiểm tra kết quả prediction
4. Xác nhận:
   - ✅ Prediction chạy thành công
   - ✅ Kết quả hợp lý (tương đồng với test Python)
   - ✅ Thời gian inference chấp nhận được (< 200ms)

## Rollback về mô hình cũ

Nếu gặp vấn đề, quay lại mô hình cũ:

```json
{
  "use_two_stage_model": false,
  "model_path": "assets/model/breast_mobilenet_patient_split.tflite",
  ...
}
```

Sau đó rebuild app.

## Lưu ý quan trọng

### Thứ tự các lớp (Class order)
Đảm bảo `class_names` trong config khớp với thứ tự khi huấn luyện:
- Index 0 → "benign"
- Index 1 → "malignant"
- Index 2 → "normal"

### Preprocessing
App sử dụng preprocessing: `(pixel / 127.5) - 1.0`

Đảm bảo mô hình của bạn được huấn luyện với cùng preprocessing.

### Kích thước mô hình
- Embedding model: < 5 MB (khuyến nghị)
- MLP model: < 2 MB (khuyến nghị)
- Sử dụng quantization để giảm kích thước

### Performance
- MobileNetV3: ~50-100ms trên điện thoại
- MLP: ~5-10ms
- Tổng: ~100-150ms cho toàn bộ pipeline

## Xử lý lỗi

### Lỗi "Failed to load model"
- Kiểm tra đường dẫn file trong config
- Xác nhận file tồn tại trong `assets/model/`
- Kiểm tra `pubspec.yaml` đã khai báo file

### Lỗi "Shape mismatch"
- Embedding model output phải là [1, 128]
- MLP model input phải là [1, 128]
- Kiểm tra `embedding_dim` trong config

### Prediction sai
- Xác nhận class_names đúng thứ tự
- Test mô hình trong Python trước
- Kiểm tra preprocessing

## Hỗ trợ

Cần giúp đỡ? Xem:
- `MODEL_GUIDE.md` - Hướng dẫn chi tiết
- `CONFIG_EXAMPLES.md` - Ví dụ cấu hình
- `README.md` - Tài liệu tổng quan
- GitHub Issues - Báo lỗi và hỏi đáp
