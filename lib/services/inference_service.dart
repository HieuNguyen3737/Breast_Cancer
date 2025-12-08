// dart
// lib/services/inference_service.dart
// Load MobileNet embedding TFLite + MLP TFLite and run inference.
// Fixed to use named parameters for copyResize/copyCrop and explicit img.* color helpers.
//
// Usage example:
// final svc = InferenceService();
// await svc.loadModels();
// final res = await svc.predictFromFile(File(path));
// svc.close();

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';
import 'dart:math' as math;
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class InferenceService {
  Interpreter? _mbInterpreter;
  Interpreter? _mlpInterpreter;
  List<int> _mask = [];
  List<String> _labels = [];
  // Detected input tensor type for embedding model
  bool _mbInputIsUint8 = false;
  TensorType? _mbInputTensorType;

  final String mbAsset = 'assets/model/mobilenetv3_128.tflite';
  final String mlpAsset = 'assets/model/mlp_selected.tflite';
  final String maskAsset = 'assets/model/mask_indices.json';
  final String labelsAsset = 'assets/model/labels.json';

  int inputW = 224;
  int inputH = 224;
  int inputC = 3;
  int embDim = 128;

  bool _loaded = false;

  Future<void> loadModels({int numThreads = 4}) async {
    if (_loaded) return;

    final options = InterpreterOptions()..threads = numThreads;

    _mbInterpreter = await Interpreter.fromAsset(mbAsset, options: options);
    _mlpInterpreter = await Interpreter.fromAsset(mlpAsset, options: options);

    // Inspect interpreter tensors to detect expected input types/shapes
    try {
      final inTensor = _mbInterpreter!.getInputTensor(0);
      _mbInputTensorType = inTensor.type;
      _mbInputIsUint8 = (_mbInputTensorType == TensorType.uint8 || _mbInputTensorType == TensorType.int8);
      // set input shape from model
      final shape = inTensor.shape; // e.g., [1,H,W,3]
      if (shape.length >= 4) {
        inputH = shape[1];
        inputW = shape[2];
        inputC = shape[3];
      }
      debugPrint('MB embedding model input: shape=${inTensor.shape} type=${inTensor.type}');
      final outTensor = _mbInterpreter!.getOutputTensor(0);
      // set embDim from output shape
      final outShape = outTensor.shape;
      if (outShape.length >= 2) embDim = outShape[1];
      debugPrint('MB embedding model output: shape=${outTensor.shape} type=${outTensor.type}');
      final mlpIn = _mlpInterpreter!.getInputTensor(0);
      final mlpOut = _mlpInterpreter!.getOutputTensor(0);
      debugPrint('MLP input: shape=${mlpIn.shape} type=${mlpIn.type}');
      debugPrint('MLP output: shape=${mlpOut.shape} type=${mlpOut.type}');
    } catch (e) {
      debugPrint('Failed to read tensor info: $e');
    }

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

    debugPrint('Loaded mask length=${_mask.length} first=${_mask.take(10).toList()}');
    debugPrint('Loaded labels: ${_labels}');

    _loaded = true;
  }

  void close() {
    _mbInterpreter?.close();
    _mlpInterpreter?.close();
    _loaded = false;
  }

  // Preprocess image file -> Float32List NHWC single-batch (float) or Uint8List (quantized)
  // Float path: ImageNet mean/std normalization (for floating models expecting normalized inputs)
  Float32List _preprocessFloat(File file) {
    final bytes = file.readAsBytesSync();
    img.Image? image = img.decodeImage(bytes);
    if (image == null) {
      throw Exception('Could not decode image at ${file.path}');
    }

    // scale to cover then center crop
    final srcW = image.width;
    final srcH = image.height;
    final scale = (inputW / srcW) > (inputH / srcH) ? (inputW / srcW) : (inputH / srcH);
    final scaledW = (srcW * scale).round();
    final scaledH = (srcH * scale).round();

    final resized = img.copyResize(image, width: scaledW, height: scaledH);
    final x = ((resized.width - inputW) / 2).round();
    final y = ((resized.height - inputH) / 2).round();
    final cropped = img.copyCrop(resized, x: x, y: y, width: inputW, height: inputH);

    // ImageNet mean/std
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];

    // use getBytes(order: rgb) which returns a Uint8List of length W*H*3
    final rgbBytes = cropped.getBytes(order: img.ChannelOrder.rgb);
    final Float32List input = Float32List(inputW * inputH * inputC);
    for (int k = 0; k < rgbBytes.length; k++) {
      final bval = rgbBytes[k];
      input[k] = ((bval / 255.0) - mean[k % 3]) / std[k % 3];
    }
    return input;
  }

  // Uint8 path: returns NHWC uint8 bytes [R,G,B, R,G,B, ...]
  Uint8List _preprocessUint8(File file) {
    final bytes = file.readAsBytesSync();
    img.Image? image = img.decodeImage(bytes);
    if (image == null) {
      throw Exception('Could not decode image at ${file.path}');
    }
    final srcW = image.width;
    final srcH = image.height;
    final scale = (inputW / srcW) > (inputH / srcH) ? (inputW / srcW) : (inputH / srcH);
    final scaledW = (srcW * scale).round();
    final scaledH = (srcH * scale).round();
    final resized = img.copyResize(image, width: scaledW, height: scaledH);
    final x = ((resized.width - inputW) / 2).round();
    final y = ((resized.height - inputH) / 2).round();
    final cropped = img.copyCrop(resized, x: x, y: y, width: inputW, height: inputH);

    // getBytes(order: rgb) returns RGB bytes in row-major order
    final rgbBytes = cropped.getBytes(order: img.ChannelOrder.rgb);
    return Uint8List.fromList(rgbBytes);
  }

  // Helpers to convert flat buffers into nested [1,H,W,3] lists required by some TF Lite interpreters
  List<List<List<List<double>>>> _nestedFloatFromFlat(Float32List flat, int h, int w) {
    final out = List.generate(1, (_) => List.generate(h, (_) => List.generate(w, (_) => List.filled(3, 0.0))));
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        for (int c = 0; c < 3; c++) {
          final idx = (y * w + x) * 3 + c;
          out[0][y][x][c] = flat[idx];
        }
      }
    }
    return out;
  }

  List<List<List<List<int>>>> _nestedUint8FromFlat(Uint8List flat, int h, int w) {
    final out = List.generate(1, (_) => List.generate(h, (_) => List.generate(w, (_) => List.filled(3, 0))));
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        for (int c = 0; c < 3; c++) {
          final idx = (y * w + x) * 3 + c;
          out[0][y][x][c] = flat[idx];
        }
      }
    }
    return out;
  }

  // Compute softmaxed probabilities (safe): always expose probs_soft
  List<double> _softmax(List<double> xs) {
    if (xs.isEmpty) return xs;
    final m = xs.reduce((a, b) => a > b ? a : b);
    final exps = xs.map((v) => math.exp(v - m)).toList();
    final s = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / s).toList();
  }

  // Additional preprocess variants for diagnostics
  Float32List _preprocessMinusOne(File file) {
    // scales to [-1,1] using /127.5 - 1
    final bytes = file.readAsBytesSync();
    img.Image? image = img.decodeImage(bytes);
    if (image == null) throw Exception('Cannot decode image');
    final srcW = image.width, srcH = image.height;
    final scale = (inputW / srcW) > (inputH / srcH) ? (inputW / srcW) : (inputH / srcH);
    final resized = img.copyResize(image, width: (srcW * scale).round(), height: (srcH * scale).round());
    final x = ((resized.width - inputW) / 2).round();
    final y = ((resized.height - inputH) / 2).round();
    final cropped = img.copyCrop(resized, x: x, y: y, width: inputW, height: inputH);
    final bytesRgb = cropped.getBytes(order: img.ChannelOrder.rgb);
    final out = Float32List(inputW * inputH * 3);
    for (int i = 0; i < bytesRgb.length; i++) {
      out[i] = (bytesRgb[i] / 127.5) - 1.0;
    }
    return out;
  }

  Float32List _preprocessZeroOne(File file) {
    final bytes = file.readAsBytesSync();
    img.Image? image = img.decodeImage(bytes);
    if (image == null) throw Exception('Cannot decode image');
    final srcW = image.width, srcH = image.height;
    final scale = (inputW / srcW) > (inputH / srcH) ? (inputW / srcW) : (inputH / srcH);
    final resized = img.copyResize(image, width: (srcW * scale).round(), height: (srcH * scale).round());
    final x = ((resized.width - inputW) / 2).round();
    final y = ((resized.height - inputH) / 2).round();
    final cropped = img.copyCrop(resized, x: x, y: y, width: inputW, height: inputH);
    final bytesRgb = cropped.getBytes(order: img.ChannelOrder.rgb);
    final out = Float32List(inputW * inputH * 3);
    for (int i = 0; i < bytesRgb.length; i++) {
      out[i] = (bytesRgb[i] / 255.0);
    }
    return out;
  }

  // Diagnostic runner: run inference with multiple preprocessing modes and return map of results
  Future<Map<String, Map<String, dynamic>>> predictWithPreprocessingModes(File file) async {
    if (!_loaded) throw Exception('Models not loaded');
    // Choose modes compatible with model input type
    final List<String> modes = _mbInputIsUint8 ? ['uint8'] : ['imagenet', 'minus_one', 'zero_one'];
    final Map<String, Map<String, dynamic>> results = {};
    for (final m in modes) {
      try {
        dynamic mbInput;
        if (m == 'uint8') {
          final flat = _preprocessUint8(file);
          mbInput = _nestedUint8FromFlat(flat, inputH, inputW);
        } else if (m == 'minus_one') {
          final flat = _preprocessMinusOne(file);
          mbInput = _nestedFloatFromFlat(flat, inputH, inputW);
        } else if (m == 'zero_one') {
          final flat = _preprocessZeroOne(file);
          mbInput = _nestedFloatFromFlat(flat, inputH, inputW);
        } else {
          // imagenet (existing float path)
          final flat = _preprocessFloat(file);
          mbInput = _nestedFloatFromFlat(flat, inputH, inputW);
        }

        // run embedding
        final mbOutput = List.filled(1, List.filled(embDim, 0.0));
        _mbInterpreter!.run(mbInput, mbOutput);
        final embedding = (mbOutput[0] as List).map((e) => (e as num).toDouble()).toList();

        // apply mask
        final k = _mask.length;
        final selected = List<double>.filled(k, 0.0);
        for (int i = 0; i < k; i++) selected[i] = embedding[_mask[i]];

        // run mlp
        final mlpOutput = List.filled(1, List.filled(_labels.length, 0.0));
        _mlpInterpreter!.run([selected], mlpOutput);
        final probsRaw = (mlpOutput[0] as List).map((e) => (e as num).toDouble()).toList();
        final probs = _softmax(probsRaw);
        int argmax = 0; double best = probs[0];
        for (int i = 1; i < probs.length; i++) if (probs[i] > best) { best = probs[i]; argmax = i; }
        final label = (argmax < _labels.length) ? _labels[argmax] : 'unknown';
        results[m] = {
          'label': label,
          'probs': probs,
          'probs_raw': probsRaw,
          'best_confidence': best,
        };
      } catch (e) {
        // Provide a clearer message including mode and exception
        results[m] = {'error': 'Mode=$m exception: ${e.toString()}'};
      }
    }
    return results;
  }

  // Run full pipeline: image file -> {label, probs, embedding, selected_embedding}
  Future<Map<String, dynamic>> predictFromFile(File file, {bool autoSelectPreprocessing = true}) async {
    if (!_loaded) {
      throw Exception('Models not loaded. Call loadModels() first.');
    }

    // If model uses float input and auto-select is enabled, run diagnostics and pick best confidence
    if (!_mbInputIsUint8 && autoSelectPreprocessing) {
      try {
        final diag = await predictWithPreprocessingModes(file);
        // find best by best_confidence
        String bestMode = diag.keys.first;
        double bestConf = -1.0;
        Map<String, dynamic>? bestResult;
        diag.forEach((mode, r) {
          if (r.containsKey('best_confidence')) {
            final c = (r['best_confidence'] as num).toDouble();
            if (c > bestConf) {
              bestConf = c;
              bestMode = mode;
              bestResult = r;
            }
          }
        });
        if (bestResult != null) {
          final br = bestResult!;
          return {
            'label': br['label'],
            'probs': br['probs'],
            'probs_raw': br['probs_raw'],
            'embedding': null,
            'selected_embedding': null,
            'pred_index': (br['probs'] as List).indexWhere((p) => p == bestConf),
            'diagnostic_mode': bestMode,
            'best_confidence': bestConf,
          };
        }
      } catch (e) {
        debugPrint('Auto preprocessing selection failed: $e');
        // fall through to standard pipeline
      }
    }

    dynamic mbInput;
    if (_mbInputIsUint8) {
      final flat = _preprocessUint8(file);
      mbInput = _nestedUint8FromFlat(flat, inputH, inputW);
    } else {
      final flat = _preprocessFloat(file);
      mbInput = _nestedFloatFromFlat(flat, inputH, inputW);
    }

    // run embedding
    final mbOutput = List.filled(1, List.filled(embDim, 0.0));
    _mbInterpreter!.run(mbInput, mbOutput);
    final embedding = (mbOutput[0] as List).map((e) => (e as num).toDouble()).toList();

    // apply mask
    final k = _mask.length;
    final selected = List<double>.filled(k, 0.0);
    for (int i = 0; i < k; i++) selected[i] = embedding[_mask[i]];

    // run mlp
    final mlpOutput = List.filled(1, List.filled(_labels.length, 0.0));
    _mlpInterpreter!.run([selected], mlpOutput);
    final probsRaw = (mlpOutput[0] as List).map((e) => (e as num).toDouble()).toList();
    final probs = _softmax(probsRaw);
    int argmax = 0; double best = probs[0];
    for (int i = 1; i < probs.length; i++) if (probs[i] > best) { best = probs[i]; argmax = i; }
    final label = (argmax < _labels.length) ? _labels[argmax] : 'unknown';
    return {
      'label': label,
      'probs': probs,
      'probs_raw': probsRaw,
      'embedding': embedding,
      'selected_embedding': selected,
      'pred_index': argmax,
      'diagnostic_mode': null,
      'best_confidence': best,
    };
  }
}
