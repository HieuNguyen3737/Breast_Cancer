import 'dart:io';
import 'dart:typed_data';
import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as im;

/// InferenceService implements the two-model TFLite workflow:
/// 1. MobileNetV3 embedding model: produces 128-D float embedding
/// 2. MLP classifier model: takes selected k-D embedding (via mask) and outputs 3-class softmax
///
/// This service handles:
/// - Loading both TFLite models from assets
/// - Loading mask indices and labels from JSON
/// - Image preprocessing (resize, crop, normalize with ImageNet stats)
/// - Running the two-stage inference pipeline
/// - Returning predictions with probabilities
class InferenceService {
  // MobileNetV3 embedding model interpreter
  Interpreter? _embeddingInterpreter;
  
  // MLP classifier model interpreter
  Interpreter? _classifierInterpreter;
  
  // Mask indices for selecting features from the 128-D embedding
  List<int>? _maskIndices;
  
  // Class labels (e.g., ['benign', 'malignant', 'normal'])
  List<String> _labels = ['benign', 'malignant', 'normal'];
  
  // Model input shape for embedding model (expected: [1, 224, 224, 3])
  late List<int> _embeddingInputShape;
  
  // Embedding output shape (expected: [1, 128])
  late List<int> _embeddingOutputShape;
  
  // Classifier output shape (expected: [1, 3] for 3-class softmax)
  late List<int> _classifierOutputShape;
  
  // ImageNet normalization constants
  // Mean values for RGB channels
  static const List<double> _imagenetMean = [0.485, 0.456, 0.406];
  // Std values for RGB channels
  static const List<double> _imagenetStd = [0.229, 0.224, 0.225];
  
  // Number of threads for inference (configurable)
  final int numThreads;
  
  // Flag to track if models are loaded
  bool _isLoaded = false;
  
  /// Constructor
  /// [numThreads] - Number of threads to use for inference (default: 4)
  InferenceService({this.numThreads = 4});
  
  /// Load both TFLite models and configuration files from assets
  /// 
  /// Expected assets:
  /// - assets/models/mobilenetv3_128.tflite (embedding model)
  /// - assets/models/mlp_selected.tflite (classifier model)
  /// - assets/models/mask_indices.json (feature selection mask)
  /// - assets/models/labels.json (class labels)
  ///
  /// Throws exception if models cannot be loaded or if shapes are invalid
  Future<void> loadModels() async {
    if (_isLoaded) {
      debugPrint('Models already loaded');
      return;
    }
    
    try {
      debugPrint('Loading embedding model...');
      // Load MobileNetV3 embedding model
      _embeddingInterpreter = await Interpreter.fromAsset(
        'assets/models/mobilenetv3_128.tflite',
        options: InterpreterOptions()..threads = numThreads,
        // Note: For GPU acceleration, uncomment the following:
        // options: InterpreterOptions()
        //   ..threads = numThreads
        //   ..addDelegate(GpuDelegate()),
        // For NNAPI (Android), use:
        // options: InterpreterOptions()
        //   ..addDelegate(NnApiDelegate()),
      );
      
      // Get embedding model tensor shapes
      final embInputTensor = _embeddingInterpreter!.getInputTensor(0);
      final embOutputTensor = _embeddingInterpreter!.getOutputTensor(0);
      _embeddingInputShape = embInputTensor.shape;
      _embeddingOutputShape = embOutputTensor.shape;
      
      // Validate embedding model shapes
      if (_embeddingInputShape.length != 4 || 
          _embeddingInputShape[1] != 224 || 
          _embeddingInputShape[2] != 224 ||
          _embeddingInputShape[3] != 3) {
        throw Exception(
          'Invalid embedding model input shape: $_embeddingInputShape. '
          'Expected [1, 224, 224, 3]'
        );
      }
      
      if (_embeddingOutputShape.length != 2 || _embeddingOutputShape[1] != 128) {
        throw Exception(
          'Invalid embedding model output shape: $_embeddingOutputShape. '
          'Expected [1, 128]'
        );
      }
      
      debugPrint('Embedding model loaded successfully');
      debugPrint('  Input shape: $_embeddingInputShape');
      debugPrint('  Output shape: $_embeddingOutputShape');
      
      debugPrint('Loading classifier model...');
      // Load MLP classifier model
      _classifierInterpreter = await Interpreter.fromAsset(
        'assets/models/mlp_selected.tflite',
        options: InterpreterOptions()..threads = numThreads,
      );
      
      // Get classifier model tensor shapes
      final clsOutputTensor = _classifierInterpreter!.getOutputTensor(0);
      _classifierOutputShape = clsOutputTensor.shape;
      
      // Validate classifier output shape (should be [1, 3] for 3-class)
      if (_classifierOutputShape.length != 2 || _classifierOutputShape[1] != 3) {
        debugPrint(
          'Warning: Classifier output shape is $_classifierOutputShape, '
          'expected [1, 3] for 3-class classification'
        );
      }
      
      debugPrint('Classifier model loaded successfully');
      debugPrint('  Output shape: $_classifierOutputShape');
      
      // Load mask indices from JSON
      debugPrint('Loading mask indices...');
      final maskJson = await rootBundle.loadString('assets/models/mask_indices.json');
      final maskData = json.decode(maskJson);
      
      if (maskData is List) {
        _maskIndices = maskData.cast<int>();
      } else {
        throw Exception('Invalid mask_indices.json format. Expected a list of integers.');
      }
      
      // Validate mask indices
      if (_maskIndices == null || _maskIndices!.isEmpty) {
        throw Exception('Mask indices are empty');
      }
      
      // Check that all indices are within valid range [0, 127]
      for (int idx in _maskIndices!) {
        if (idx < 0 || idx >= 128) {
          throw Exception(
            'Invalid mask index: $idx. All indices must be in range [0, 127]'
          );
        }
      }
      
      debugPrint('Mask indices loaded: ${_maskIndices!.length} features selected');
      
      // Load class labels from JSON (if available)
      try {
        final labelsJson = await rootBundle.loadString('assets/models/labels.json');
        final labelsData = json.decode(labelsJson);
        
        if (labelsData is List) {
          _labels = labelsData.cast<String>();
          debugPrint('Labels loaded: $_labels');
        } else if (labelsData is Map && labelsData.containsKey('labels')) {
          _labels = (labelsData['labels'] as List).cast<String>();
          debugPrint('Labels loaded: $_labels');
        }
      } catch (e) {
        debugPrint('Could not load labels.json, using defaults: $e');
      }
      
      _isLoaded = true;
      debugPrint('All models and configurations loaded successfully');
      
    } catch (e) {
      debugPrint('Error loading models: $e');
      // Clean up if partial load occurred
      _embeddingInterpreter?.close();
      _classifierInterpreter?.close();
      _embeddingInterpreter = null;
      _classifierInterpreter = null;
      rethrow;
    }
  }
  
  /// Predict from an image file
  /// 
  /// [imageFile] - Image file (PNG/JPG/JPEG)
  /// 
  /// Returns a map containing:
  /// - 'label': predicted class label (string)
  /// - 'probabilities': list of probabilities for each class (List<double>)
  /// - 'confidence': confidence of the predicted class (double)
  /// - 'embedding_time_ms': time taken for embedding extraction (int)
  /// - 'classification_time_ms': time taken for classification (int)
  /// - 'total_time_ms': total inference time (int)
  ///
  /// Throws exception if models are not loaded or if inference fails
  Future<Map<String, dynamic>> predictFromFile(File imageFile) async {
    if (!_isLoaded) {
      await loadModels();
    }
    
    final totalStartTime = DateTime.now();
    
    try {
      // Step 1: Preprocess image
      debugPrint('Preprocessing image...');
      final preprocessStartTime = DateTime.now();
      final inputTensor = await _preprocessImage(imageFile);
      final preprocessTime = DateTime.now().difference(preprocessStartTime).inMilliseconds;
      debugPrint('Preprocessing completed in ${preprocessTime}ms');
      
      // Step 2: Run embedding model
      debugPrint('Running embedding model...');
      final embeddingStartTime = DateTime.now();
      final embedding = _runEmbeddingModel(inputTensor);
      final embeddingTime = DateTime.now().difference(embeddingStartTime).inMilliseconds;
      debugPrint('Embedding extraction completed in ${embeddingTime}ms');
      
      // Validate embedding length
      if (embedding.length != 128) {
        throw Exception(
          'Invalid embedding length: ${embedding.length}. Expected 128'
        );
      }
      
      // Step 3: Apply mask to select features
      debugPrint('Applying feature mask...');
      final maskedEmbedding = _applyMask(embedding);
      debugPrint('Selected ${maskedEmbedding.length} features from embedding');
      
      // Step 4: Run classifier model
      debugPrint('Running classifier model...');
      final classificationStartTime = DateTime.now();
      final probabilities = _runClassifierModel(maskedEmbedding);
      final classificationTime = DateTime.now().difference(classificationStartTime).inMilliseconds;
      debugPrint('Classification completed in ${classificationTime}ms');
      
      // Step 5: Get predicted class
      int predictedClass = 0;
      double maxProb = probabilities[0];
      for (int i = 1; i < probabilities.length; i++) {
        if (probabilities[i] > maxProb) {
          maxProb = probabilities[i];
          predictedClass = i;
        }
      }
      
      final predictedLabel = predictedClass < _labels.length 
          ? _labels[predictedClass] 
          : 'unknown';
      
      final totalTime = DateTime.now().difference(totalStartTime).inMilliseconds;
      
      debugPrint('Prediction: $predictedLabel (confidence: ${maxProb.toStringAsFixed(4)})');
      debugPrint('Total inference time: ${totalTime}ms');
      
      return {
        'label': predictedLabel,
        'probabilities': probabilities,
        'confidence': maxProb,
        'predicted_class_index': predictedClass,
        'embedding_time_ms': embeddingTime,
        'classification_time_ms': classificationTime,
        'preprocessing_time_ms': preprocessTime,
        'total_time_ms': totalTime,
      };
      
    } catch (e) {
      debugPrint('Error during prediction: $e');
      rethrow;
    }
  }
  
  /// Preprocess image to model input format
  /// 
  /// Steps:
  /// 1. Decode image
  /// 2. Resize/center-crop to 224x224
  /// 3. Convert to RGB float32
  /// 4. Normalize with ImageNet mean/std
  /// 5. Output NHWC float32 tensor
  ///
  /// Returns Float32List in NHWC format [1, 224, 224, 3]
  Future<Float32List> _preprocessImage(File imageFile) async {
    // Decode image
    final bytes = await imageFile.readAsBytes();
    final image = im.decodeImage(bytes);
    
    if (image == null) {
      throw Exception('Failed to decode image');
    }
    
    // Center crop to square
    final size = image.width < image.height ? image.width : image.height;
    final offsetX = (image.width - size) ~/ 2;
    final offsetY = (image.height - size) ~/ 2;
    final cropped = im.copyCrop(image, 
      x: offsetX, 
      y: offsetY, 
      width: size, 
      height: size
    );
    
    // Resize to 224x224
    final resized = im.copyResize(
      cropped,
      width: 224,
      height: 224,
      interpolation: im.Interpolation.linear,
    );
    
    // Convert to float32 and normalize with ImageNet stats
    // ImageNet mean: [0.485, 0.456, 0.406]
    // ImageNet std: [0.229, 0.224, 0.225]
    final inputSize = 224 * 224 * 3;
    final input = Float32List(inputSize);
    
    int pixelIndex = 0;
    for (int y = 0; y < 224; y++) {
      for (int x = 0; x < 224; x++) {
        final pixel = resized.getPixel(x, y);
        
        // Get RGB values (0-255)
        final r = pixel.r / 255.0;
        final g = pixel.g / 255.0;
        final b = pixel.b / 255.0;
        
        // Normalize using ImageNet mean and std
        // Formula: (value - mean) / std
        input[pixelIndex++] = (r - _imagenetMean[0]) / _imagenetStd[0];
        input[pixelIndex++] = (g - _imagenetMean[1]) / _imagenetStd[1];
        input[pixelIndex++] = (b - _imagenetMean[2]) / _imagenetStd[2];
      }
    }
    
    return input;
  }
  
  /// Run the embedding model on preprocessed input
  /// 
  /// [input] - Preprocessed image tensor in NHWC format
  /// 
  /// Returns Float32List of embedding (length 128)
  Float32List _runEmbeddingModel(Float32List input) {
    // Reshape input to [1, 224, 224, 3]
    final inputReshaped = input.buffer.asFloat32List();
    
    // Prepare output buffer for embedding [1, 128]
    final outputBuffer = Float32List(128);
    
    // Run inference
    // Note: For quantized models, you would need to convert input to Uint8List
    // and handle quantization parameters (scale, zero_point)
    _embeddingInterpreter!.run(inputReshaped, outputBuffer);
    
    return outputBuffer;
  }
  
  /// Apply mask indices to select features from embedding
  /// 
  /// [embedding] - Full 128-D embedding
  /// 
  /// Returns Float32List of selected features (length = mask_indices.length)
  Float32List _applyMask(Float32List embedding) {
    final selectedFeatures = Float32List(_maskIndices!.length);
    
    for (int i = 0; i < _maskIndices!.length; i++) {
      final idx = _maskIndices![i];
      selectedFeatures[i] = embedding[idx];
    }
    
    return selectedFeatures;
  }
  
  /// Run the classifier model on masked embedding
  /// 
  /// [maskedEmbedding] - Selected features from embedding
  /// 
  /// Returns List<double> of class probabilities (length 3)
  List<double> _runClassifierModel(Float32List maskedEmbedding) {
    // Prepare output buffer for softmax probabilities [1, 3]
    final outputBuffer = Float32List(_classifierOutputShape[1]);
    
    // Run inference
    // Note: For quantized models, you would need to handle quantization/dequantization
    _classifierInterpreter!.run(maskedEmbedding, outputBuffer);
    
    // Convert to List<double>
    return outputBuffer.toList();
  }
  
  /// Close and release all resources
  void close() {
    _embeddingInterpreter?.close();
    _classifierInterpreter?.close();
    _embeddingInterpreter = null;
    _classifierInterpreter = null;
    _isLoaded = false;
    debugPrint('InferenceService closed and resources released');
  }
  
  /// Check if models are loaded
  bool get isLoaded => _isLoaded;
  
  /// Get current class labels
  List<String> get labels => List.unmodifiable(_labels);
  
  /// Get number of selected features
  int? get numSelectedFeatures => _maskIndices?.length;
}
