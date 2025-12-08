// dart
// lib/services/inference_service.dart
// Load MobileNet embedding TFLite + MLP TFLite and run inference with diagnostics.
// Supports multiple preprocessing modes to match different model training schemes.
//
// Usage example:
// final svc = InferenceService();
// await svc.loadModels();
// final res = await svc.predictFromFile(File(path));
// final diagnostics = await svc.predictWithPreprocessingModes(File(path));
// svc.close();

import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class InferenceService {
  Interpreter? _mbInterpreter;
  Interpreter? _mlpInterpreter;
  List<int> _mask = [];
  List<String> _labels = [];
  bool _mbInputIsUint8 = false;

  final String mbAsset = 'assets/model/mobilenetv3_128.tflite';
  final String mlpAsset = 'assets/model/mlp_selected.tflite';
  final String maskAsset = 'assets/model/mask_indices.json';
  final String labelsAsset = 'assets/model/labels.json';

  final int inputW = 224;
  final int inputH = 224;
  final int inputC = 3;
  final int embDim = 128;

  bool _loaded = false;

  Future<void> loadModels({int numThreads = 4}) async {
    if (_loaded) return;

    final options = InterpreterOptions()..threads = numThreads;

    _mbInterpreter = await Interpreter.fromAsset(mbAsset, options: options);
    _mlpInterpreter = await Interpreter.fromAsset(mlpAsset, options: options);

    final maskStr = await rootBundle.loadString(maskAsset);
    final maskJson = json.decode(maskStr) as List<dynamic>;
    _mask = maskJson.map((e) => (e as num).toInt()).toList();

    final lblStr = await rootBundle.loadString(labelsAsset);
    final lblJson = json.decode(lblStr) as List<dynamic>;
    _labels = lblJson.map((e) => e.toString()).toList();

    if (_mask.any((i) => i < 0 || i >= embDim)) {
      throw Exception('mask_indices.json contains index out of range [0,${embDim-1}]');
    }
    if (_labels.isEmpty) {
      throw Exception('labels.json is empty or invalid');
    }

    // Detect input tensor type
    final inputTensor = _mbInterpreter!.getInputTensor(0);
    _mbInputIsUint8 = inputTensor.type == TensorType.uint8;
    
    debugPrint('--- InferenceService Loaded ---');
    debugPrint('MobileNet input: shape=${inputTensor.shape}, type=${inputTensor.type}');
    debugPrint('Input is uint8: $_mbInputIsUint8');
    debugPrint('Mask indices: ${_mask.length} dims');
    debugPrint('Labels: $_labels');
    debugPrint('-------------------------------');

    _loaded = true;
  }

  void close() {
    _mbInterpreter?.close();
    _mlpInterpreter?.close();
    _loaded = false;
  }

  // Helper: Softmax function
  List<double> _softmax(List<double> xs) {
    if (xs.isEmpty) return xs;
    final m = xs.reduce((a, b) => a > b ? a : b);
    final exps = xs.map((v) => math.exp(v - m)).toList();
    final s = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / s).toList();
  }

  // Helper: Decode and crop image
  img.Image _loadAndCropImage(File file) {
    final bytes = file.readAsBytesSync();
    img.Image? image = img.decodeImage(bytes);
    if (image == null) {
      throw Exception('Could not decode image at ${file.path}');
    }

    // Scale to cover then center crop
    final srcW = image.width;
    final srcH = image.height;
    final scale = (inputW / srcW) > (inputH / srcH) ? (inputW / srcW) : (inputH / srcH);
    final scaledW = (srcW * scale).round();
    final scaledH = (srcH * scale).round();

    final resized = img.copyResize(image, width: scaledW, height: scaledH);

    final x = ((resized.width - inputW) / 2).round();
    final y = ((resized.height - inputH) / 2).round();
    final cropped = img.copyCrop(resized, x: x, y: y, width: inputW, height: inputH);
    
    return cropped;
  }

  // Preprocessing: ImageNet normalization (mean/std)
  Float32List _preprocessFloat(File file) {
    final cropped = _loadAndCropImage(file);
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];

    final Float32List input = Float32List(inputW * inputH * inputC);
    int idx = 0;
    for (int j = 0; j < inputH; j++) {
      for (int i = 0; i < inputW; i++) {
        final pixel = cropped.getPixel(i, j);
        final int pv = pixel.toInt();
        final double r = (((pv >> 16) & 0xFF) / 255.0 - mean[0]) / std[0];
        final double g = (((pv >> 8) & 0xFF) / 255.0 - mean[1]) / std[1];
        final double b = ((pv & 0xFF) / 255.0 - mean[2]) / std[2];
        input[idx++] = r;
        input[idx++] = g;
        input[idx++] = b;
      }
    }
    return input;
  }

  // Preprocessing: Scale to -1..1
  Float32List _preprocessMinusOne(File file) {
    final cropped = _loadAndCropImage(file);
    final Float32List input = Float32List(inputW * inputH * inputC);
    int idx = 0;
    for (int j = 0; j < inputH; j++) {
      for (int i = 0; i < inputW; i++) {
        final pixel = cropped.getPixel(i, j);
        final int pv = pixel.toInt();
        final double r = ((pv >> 16) & 0xFF) / 127.5 - 1.0;
        final double g = ((pv >> 8) & 0xFF) / 127.5 - 1.0;
        final double b = (pv & 0xFF) / 127.5 - 1.0;
        input[idx++] = r;
        input[idx++] = g;
        input[idx++] = b;
      }
    }
    return input;
  }

  // Preprocessing: Scale to 0..1
  Float32List _preprocessZeroOne(File file) {
    final cropped = _loadAndCropImage(file);
    final Float32List input = Float32List(inputW * inputH * inputC);
    int idx = 0;
    for (int j = 0; j < inputH; j++) {
      for (int i = 0; i < inputW; i++) {
        final pixel = cropped.getPixel(i, j);
        final int pv = pixel.toInt();
        final double r = ((pv >> 16) & 0xFF) / 255.0;
        final double g = ((pv >> 8) & 0xFF) / 255.0;
        final double b = (pv & 0xFF) / 255.0;
        input[idx++] = r;
        input[idx++] = g;
        input[idx++] = b;
      }
    }
    return input;
  }

  // Preprocessing: Uint8 raw bytes
  Uint8List _preprocessUint8(File file) {
    final cropped = _loadAndCropImage(file);
    final Uint8List input = Uint8List(inputW * inputH * inputC);
    int idx = 0;
    for (int j = 0; j < inputH; j++) {
      for (int i = 0; i < inputW; i++) {
        final pixel = cropped.getPixel(i, j);
        final int pv = pixel.toInt();
        input[idx++] = (pv >> 16) & 0xFF;  // R
        input[idx++] = (pv >> 8) & 0xFF;   // G
        input[idx++] = pv & 0xFF;          // B
      }
    }
    return input;
  }

  // Run inference with a specific preprocessing
  Future<Map<String, dynamic>> _runInference(dynamic inputData) async {
    // Prepare input in the format expected by TFLite interpreter
    // For float models: nested List [1, h, w, 3]
    // For uint8 models: nested List [1, h, w, 3] of ints
    
    dynamic mbInput;
    if (inputData is Float32List) {
      // Convert Float32List to nested list structure [1, h, w, 3]
      mbInput = List.generate(1, (_) => 
        List.generate(inputH, (y) => 
          List.generate(inputW, (x) => 
            List.generate(inputC, (c) {
              final idx = (y * inputW + x) * inputC + c;
              return inputData[idx];
            })
          )
        )
      );
    } else if (inputData is Uint8List) {
      // Convert Uint8List to nested list structure [1, h, w, 3] of ints
      mbInput = List.generate(1, (_) => 
        List.generate(inputH, (y) => 
          List.generate(inputW, (x) => 
            List.generate(inputC, (c) {
              final idx = (y * inputW + x) * inputC + c;
              return inputData[idx];
            })
          )
        )
      );
    } else {
      throw Exception('Unsupported input data type');
    }

    // Prepare output buffer for embedding [1, embDim]
    final mbOutput = List.generate(1, (_) => List.filled(embDim, 0.0));
    _mbInterpreter!.run(mbInput, mbOutput);
    final embedding = (mbOutput[0] as List).map((e) => (e as num).toDouble()).toList();

    // Apply mask
    final k = _mask.length;
    final selected = List<double>.filled(k, 0.0);
    for (int i = 0; i < k; i++) {
      selected[i] = embedding[_mask[i]];
    }

    // Run MLP: input shape [1, k]
    final mlpInput = [selected];
    final mlpOutput = List.generate(1, (_) => List.filled(_labels.length, 0.0));
    _mlpInterpreter!.run(mlpInput, mlpOutput);
    final probsRaw = (mlpOutput[0] as List).map((e) => (e as num).toDouble()).toList();
    
    // Apply softmax to get probabilities
    final probs = _softmax(probsRaw);

    // Find argmax
    int argmax = 0;
    double best = probs[0];
    for (int i = 1; i < probs.length; i++) {
      if (probs[i] > best) {
        best = probs[i];
        argmax = i;
      }
    }
    final predictedLabel = _labels[argmax];

    return {
      'label': predictedLabel,
      'probs': probs,
      'probs_raw': probsRaw,
      'best_confidence': best,
      'pred_index': argmax,
      'embedding': embedding,
      'selected_embedding': selected,
    };
  }

  // Run diagnostics: test all preprocessing modes
  Future<Map<String, Map<String, dynamic>>> predictWithPreprocessingModes(File file) async {
    if (!_loaded) {
      throw Exception('Models not loaded. Call loadModels() first.');
    }

    final results = <String, Map<String, dynamic>>{};

    // Test ImageNet preprocessing
    try {
      final inputData = _preprocessFloat(file);
      final result = await _runInference(inputData);
      results['imagenet'] = result;
    } catch (e) {
      results['imagenet'] = {'error': e.toString()};
      debugPrint('ImageNet preprocessing failed: $e');
    }

    // Test -1..1 preprocessing
    try {
      final inputData = _preprocessMinusOne(file);
      final result = await _runInference(inputData);
      results['minus_one'] = result;
    } catch (e) {
      results['minus_one'] = {'error': e.toString()};
      debugPrint('Minus-one preprocessing failed: $e');
    }

    // Test 0..1 preprocessing
    try {
      final inputData = _preprocessZeroOne(file);
      final result = await _runInference(inputData);
      results['zero_one'] = result;
    } catch (e) {
      results['zero_one'] = {'error': e.toString()};
      debugPrint('Zero-one preprocessing failed: $e');
    }

    // Test uint8 preprocessing
    try {
      final inputData = _preprocessUint8(file);
      final result = await _runInference(inputData);
      results['uint8'] = result;
    } catch (e) {
      results['uint8'] = {'error': e.toString()};
      debugPrint('Uint8 preprocessing failed: $e');
    }

    return results;
  }

  // Run full pipeline with auto-selected preprocessing (or default)
  Future<Map<String, dynamic>> predictFromFile(File file, {bool autoSelectPreprocessing = false}) async {
    if (!_loaded) {
      throw Exception('Models not loaded. Call loadModels() first.');
    }

    if (autoSelectPreprocessing && !_mbInputIsUint8) {
      // Run diagnostics and pick the best
      final diagnostics = await predictWithPreprocessingModes(file);
      
      String? bestMode;
      double bestConfidence = 0.0;
      
      for (final entry in diagnostics.entries) {
        if (entry.value.containsKey('error')) continue;
        final conf = entry.value['best_confidence'] as double;
        if (conf > bestConfidence) {
          bestConfidence = conf;
          bestMode = entry.key;
        }
      }
      
      if (bestMode != null) {
        final result = Map<String, dynamic>.from(diagnostics[bestMode]!);
        result['preprocessing_mode'] = bestMode;
        return result;
      }
    }

    // Default: use ImageNet preprocessing for float, uint8 for uint8 models
    if (_mbInputIsUint8) {
      final inputData = _preprocessUint8(file);
      return _runInference(inputData);
    } else {
      final inputData = _preprocessFloat(file);
      return _runInference(inputData);
    }
  }
}
