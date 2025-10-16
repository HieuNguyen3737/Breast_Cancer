import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/foundation.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as im;

class TFLiteService {
  static Interpreter? _interpreter;
  static late List<int> _inShape;   // [1,H,W,3]
  static late List<int> _outShape;  // [1,1] (binary) hoặc [1,3] (multiclass)
  static late TfLiteType _inType;   // thường float32
  static late TfLiteType _outType;

  // Nhãn đa lớp (nếu model là softmax). Đảm bảo thứ tự khớp khi train.
  static const List<String> _labels = ['benign', 'malignant', 'normal'];

  static Future<void> loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset(
        // ĐƯỜNG DẪN phải khớp với pubspec.yaml
        'assets/models/breast_mobilenet_patient_split.tflite',
        options: InterpreterOptions()..threads = 2,
      );
      final inputTensor  = _interpreter!.getInputTensor(0);
      final outputTensor = _interpreter!.getOutputTensor(0);
      _inShape  = inputTensor.shape;   // ví dụ [1,224,224,3]
      _outShape = outputTensor.shape;  // [1,1] hoặc [1,3]
      _inType   = inputTensor.type as TfLiteType;
      _outType  = outputTensor.type as TfLiteType;

      debugPrint('--- Model Details ---');
      debugPrint('Input  : shape=$_inShape type=$_inType');
      debugPrint('Output : shape=$_outShape type=$_outType');
      debugPrint('---------------------');
      debugPrint('Model loaded successfully.');
    } catch (e) {
      debugPrint('Failed to load model: $e');
      rethrow;
    }
  }

  /// Dự đoán từ file ảnh (PNG/JPG).
  /// - Binary → {'prob': double, 'threshold': double, 'decision': 'Positive/Negative'}
  /// - Multiclass → {'probs': List<double>, 'label': String}
  static Future<Map<String, dynamic>> predictFromImage(
      File file, {
        double? thresholdForBinary, // ví dụ: 0.31
      }) async {
    if (_interpreter == null) await loadModel();

    // 1) Decode + resize đúng kích thước input
    final h = _inShape[1], w = _inShape[2];
    final img = await _decodeToRgb(file);
    final resized = im.copyResize(
      img, width: w, height: h, interpolation: im.Interpolation.linear,
    );

    // 2) Chuẩn hoá [-1, 1] như lúc train (Rescaling(1/127.5, offset=-1))
    final inputTensor = _toMinusOneToOneNHWC(resized); // Float32List size = H*W*3

    // 3) Run
    final inp = inputTensor.toList().reshape([1, h, w, 3]);
    final out = List.generate(_outShape[0], (_) => List.filled(_outShape[1], 0.0))
        .reshape(_outShape);

    try {
      _interpreter!.run(inp, out);
    } catch (e) {
      debugPrint('Error running model: $e');
      return {'error': 'Inference failed'};
    }

    final probs = (out as List).first.cast<double>();

    if (_outShape[1] == 1) {
      // Nhị phân
      final p = probs.first;
      final thr = thresholdForBinary ?? 0.5; // hoặc đọc từ deploy_meta.json
      final label = p >= thr ? 'Positive' : 'Negative';
      return {'prob': p, 'threshold': thr, 'decision': label};
    } else {
      // Đa lớp
      int argmax = 0; double best = probs[0];
      for (int i = 1; i < probs.length; i++) {
        if (probs[i] > best) { best = probs[i]; argmax = i; }
      }
      final label = (argmax < _labels.length) ? _labels[argmax] : 'Unknown';
      return {'probs': probs, 'label': label};
    }
  }

  static void dispose() {
    _interpreter?.close();
    _interpreter = null;
    debugPrint('Interpreter disposed.');
  }

  // ===== helpers (đều là static để gọi được trong static method) =====
  static Future<im.Image> _decodeToRgb(File f) async {
    final bytes = await f.readAsBytes();
    final img = im.decodeImage(bytes);
    if (img == null) {
      throw Exception('Cannot decode image');
    }
    // Không cần chuyển kênh: getRed/getGreen/getBlue vẫn đọc đúng với ảnh xám.
    return img;
  }

  static Float32List _toMinusOneToOneNHWC(im.Image img) {
    final w = img.width, h = img.height;
    final out = Float32List(w * h * 3);
    int i = 0;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        final p = img.getPixel(x, y);
        final r = im.getRed(p);
        final g = im.getGreen(p);
        final b = im.getBlue(p);
        out[i++] = (r / 127.5) - 1.0;
        out[i++] = (g / 127.5) - 1.0;
        out[i++] = (b / 127.5) - 1.0;
      }
    }
    return out;
  }
}
