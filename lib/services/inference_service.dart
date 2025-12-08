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
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class InferenceService {
  Interpreter? _mbInterpreter;
  Interpreter? _mlpInterpreter;
  List<int> _mask = [];
  List<String> _labels = [];

  final String mbAsset = 'assets/models/mobilenetv3_128.tflite';
  final String mlpAsset = 'assets/models/mlp_selected.tflite';
  final String maskAsset = 'assets/models/mask_indices.json';
  final String labelsAsset = 'assets/models/labels.json';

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

    _loaded = true;
  }

  void close() {
    _mbInterpreter?.close();
    _mlpInterpreter?.close();
    _loaded = false;
  }

  // Preprocess image file -> Float32List NHWC single-batch
  Float32List _preprocess(File file) {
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

    // use named parameters (newer image package requires named args)
    final resized = img.copyResize(image, width: scaledW, height: scaledH);

    final x = ((resized.width - inputW) / 2).round();
    final y = ((resized.height - inputH) / 2).round();
    // copyCrop uses named parameters
    final cropped = img.copyCrop(resized, x: x, y: y, width: inputW, height: inputH);

    // ImageNet mean/std
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];

    final Float32List input = Float32List(inputW * inputH * inputC);
    int idx = 0;
    for (int j = 0; j < inputH; j++) {
      for (int i = 0; i < inputW; i++) {
        final p = cropped.getPixel(i, j);
        // extract channels with bit ops (pixel is 0xAARRGGBB)
        final int pv = p as int;
        final double r = (((pv >> 16) & 0xFF) / 255.0 - mean[0]) / std[0];
        final double g = (((pv >> 8) & 0xFF) / 255.0 - mean[1]) / std[1];
        final double b = (((pv) & 0xFF) / 255.0 - mean[2]) / std[2];
        // NHWC order
        input[idx++] = r;
        input[idx++] = g;
        input[idx++] = b;
      }
    }
    return input;
  }

  // Run full pipeline: image file -> {label, probs, embedding, selected_embedding}
  Future<Map<String, dynamic>> predictFromFile(File file) async {
    if (!_loaded) {
      throw Exception('Models not loaded. Call loadModels() first.');
    }

    final Float32List input = _preprocess(file);
    // tflite_flutter expects input as List or TypedData structured per model input shape
    // MobileNet input: [1,224,224,3]
    final mbInput = [input]; // single batch

    // Prepare output buffer for embedding [1,128]
    final mbOutput = List.filled(1, List.filled(embDim, 0.0));
    _mbInterpreter!.run(mbInput, mbOutput);
    final embedding = (mbOutput[0] as List).map((e) => (e as num).toDouble()).toList();

    // apply mask
    final k = _mask.length;
    final selected = List<double>.filled(k, 0.0);
    for (int i = 0; i < k; i++) {
      selected[i] = embedding[_mask[i]];
    }

    // run mlp: input shape [1,k]
    final mlpInput = [selected];
    final mlpOutput = List.filled(1, List.filled(_labels.length, 0.0));
    _mlpInterpreter!.run(mlpInput, mlpOutput);
    final probs = (mlpOutput[0] as List).map((e) => (e as num).toDouble()).toList();

    // argmax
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
      'embedding': embedding,
      'selected_embedding': selected,
      'pred_index': argmax,
    };
  }
}
